"""
真实质量评估器
===============
替代原来的启发式评估器，使用真实算法：
- LiDAR: KDTree-based ICP 配准质量 + 几何分析
- Visual: OpenCV ORB 特征匹配质量
"""

import numpy as np
from typing import Dict, Tuple, Optional
from scipy.spatial import KDTree
import cv2
import logging

logger = logging.getLogger("RealScorers")


# ============================================================================
# Step 2: 激光定位质量评估 (KDTree ICP + 几何分析)
# ============================================================================

class RealLiDARQualityScorer:
    """
    基于真实点云分析的激光定位质量评估

    方法:
      1. Self-ICP: 将点云分成两半，用 KDTree ICP 互相配准
         - fitness (内点比例) → 反映点云的结构质量
         - RMSE → 反映点云噪声水平
      2. 噪声估计: 最近邻距离分布
      3. 几何退化: PCA 特征值分析

    Q_l = 0.5 * icp_fitness + 0.3 * (1 - noise_level) + 0.2 * geometric_quality
    """

    def __init__(self, icp_max_correspondence_distance: float = 0.5,
                 icp_max_iteration: int = 30):
        self.max_dist = icp_max_correspondence_distance
        self.max_iter = icp_max_iteration
        self.logger = logging.getLogger("RealLiDAR")

    def evaluate(self, point_cloud: np.ndarray,
                 env_context=None) -> Tuple[float, Dict]:
        """
        Args:
            point_cloud: (N, 3) numpy array
            env_context: not used directly, could be used for scene-adaptive thresholds

        Returns:
            q_lidar: [0, 1]
            details: dict with metrics
        """
        details = {}
        n = point_cloud.shape[0]

        if n < 50:
            return 0.0, {"error": "too_few_points", "n_points": n}

        # --- 2.1 Self-ICP: 配准质量 ---
        icp_fitness, icp_rmse, icp_details = self._self_icp(point_cloud)
        details["icp_fitness"] = icp_fitness
        details["icp_rmse"] = icp_rmse
        details["icp_inliers"] = icp_details.get("inliers", 0)

        # --- 2.2 噪声估计 ---
        noise_level = self._estimate_noise(point_cloud)
        details["noise_level"] = noise_level

        # --- 2.3 几何退化检测 ---
        degeneracy = self._detect_degeneracy(point_cloud)
        details["degeneracy"] = degeneracy

        # --- 2.4 综合评分 ---
        # fitness 越高越好, noise 越低越好, degeneracy 越低越好
        q_lidar = (
            0.45 * icp_fitness +
            0.30 * max(0, 1.0 - noise_level * 3.0) +
            0.25 * max(0, 1.0 - degeneracy)
        )
        q_lidar = float(np.clip(q_lidar, 0.0, 1.0))

        self.logger.info(
            f"ICP fitness={icp_fitness:.3f}, RMSE={icp_rmse:.3f}, "
            f"noise={noise_level:.3f}, degeneracy={degeneracy:.3f} -> Q_l={q_lidar:.4f}"
        )
        return q_lidar, details

    def _self_icp(self, pc: np.ndarray) -> Tuple[float, float, Dict]:
        """将点云对半分割，用 KDTree ICP 互相配准"""
        n = pc.shape[0]
        half = n // 2

        # 用不同的采样策略生成 source 和 target
        rs = np.random.RandomState(42)
        idx_shuffled = rs.permutation(n)
        source = pc[idx_shuffled[:half]].copy()
        target = pc[idx_shuffled[half:2*half]].copy()

        # 给 source 加个小变换，模拟配准
        theta = 0.02  # 小角度
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                       [np.sin(theta), np.cos(theta), 0],
                       [0, 0, 1]], dtype=np.float32)
        t = np.array([0.05, 0.02, -0.01], dtype=np.float32)
        source = source @ R.T + t

        # ICP 迭代
        tree = KDTree(target)
        prev_fitness = -1
        for iteration in range(self.max_iter):
            # 找最近邻
            dists, idx = tree.query(source)
            valid = dists < self.max_dist
            n_valid = np.sum(valid)
            if n_valid < 10:
                break

            # 计算配准
            src_valid = source[valid]
            tgt_valid = target[idx[valid]]
            src_centroid = np.mean(src_valid, axis=0)
            tgt_centroid = np.mean(tgt_valid, axis=0)

            src_centered = src_valid - src_centroid
            tgt_centered = tgt_valid - tgt_centroid

            # SVD 求旋转
            H = src_centered.T @ tgt_centered
            U, _, Vt = np.linalg.svd(H)
            R_iter = Vt.T @ U.T
            if np.linalg.det(R_iter) < 0:
                Vt[-1, :] *= -1
                R_iter = Vt.T @ U.T
            t_iter = tgt_centroid - src_centroid @ R_iter.T

            # 应用变换
            source = source @ R_iter.T + t_iter

            # 检查收敛
            fitness = n_valid / source.shape[0]
            if abs(fitness - prev_fitness) < 0.001:
                break
            prev_fitness = fitness

        # 最终结果
        dists, idx = tree.query(source)
        valid = dists < self.max_dist
        n_inliers = np.sum(valid)
        fitness = n_inliers / source.shape[0] if source.shape[0] > 0 else 0
        rmse = float(np.sqrt(np.mean(dists[valid] ** 2))) if n_inliers > 0 else 99.0

        return float(fitness), rmse, {"inliers": int(n_inliers)}

    def _estimate_noise(self, pc: np.ndarray) -> float:
        """估计点云噪声水平"""
        if pc.shape[0] < 20:
            return 1.0
        tree = KDTree(pc)
        # 每个点的最近邻距离 (除自身外)
        dists, idx = tree.query(pc, k=2)
        nn_dists = dists[:, 1]  # 到第2近邻的距离 (第1是自身)
        # 用 CV 评估噪声: 距离分布越分散 → 噪声越大
        mean_dist = np.mean(nn_dists)
        std_dist = np.std(nn_dists)
        if mean_dist < 1e-6:
            return 1.0
        cv = std_dist / mean_dist
        return float(np.clip(cv, 0.0, 1.0))

    def _detect_degeneracy(self, pc: np.ndarray) -> float:
        """检测退化场景（特征值集中）"""
        if pc.shape[0] < 20:
            return 1.0
        mean = np.mean(pc[:, :3], axis=0)
        centered = pc[:, :3] - mean
        cov = centered.T @ centered / pc.shape[0]
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        e_norm = eigenvalues / np.sum(eigenvalues)
        # 最大特征值占比 → 退化程度
        degeneracy = e_norm[-1]  # 最大特征值占比
        return float(np.clip(degeneracy, 0.0, 1.0))


# ============================================================================
# Step 3: 视觉定位质量评估 (OpenCV ORB 特征匹配)
# ============================================================================

class RealVisualQualityScorer:
    """
    基于 OpenCV 特征匹配的视觉定位质量评估

    方法:
      1. 提取 ORB 特征点
      2. 将图像分成左右两半，互相做特征匹配
      3. 使用 Lowe's ratio test 筛选好匹配
      4. 用匹配质量评估视觉定位可靠性

    Q_v 依赖于:
      - 特征点数量与分布
      - 匹配内点比例
      - 匹配平均距离 (越小越好)
    """

    def __init__(self, n_features: int = 1000,
                 ratio_threshold: float = 0.75):
        self.n_features = n_features
        self.ratio_thresh = ratio_threshold
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.logger = logging.getLogger("RealVisual")

    def evaluate(self, image: np.ndarray,
                 env_context=None) -> Tuple[float, Dict]:
        """
        Args:
            image: (H, W, 3) RGB uint8
            env_context: not used directly

        Returns:
            q_visual: [0, 1]
            details: dict with metrics
        """
        details = {}
        h, w = image.shape[:2]

        if image.size == 0:
            return 0.0, {"error": "empty_image"}

        # 转灰度
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # --- 3.1 提取 ORB 特征 ---
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        n_kp = len(keypoints) if keypoints is not None else 0
        details["n_keypoints"] = n_kp

        if n_kp < 10 or descriptors is None:
            return 0.1, {**details, "error": "too_few_keypoints"}

        # --- 3.2 自匹配: 图像左右两半互匹配 ---
        # 将特征点分为左右两组
        kp_list = np.array([k.pt for k in keypoints])
        left_mask = kp_list[:, 0] < w / 2
        right_mask = ~left_mask

        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)

        if n_left < 5 or n_right < 5:
            # 特征分布不均匀
            details["distribution_quality"] = 0.1
            details["good_matches"] = 0
            details["match_ratio"] = 0.0

            # 只用特征点数量和质量
            kp_density = n_kp / (h * w) * 10000  # 归一化
            response_mean = np.mean([k.response for k in keypoints]) / 100.0
            q = float(np.clip(0.5 * np.clip(kp_density, 0, 1) + 0.5 * response_mean, 0.0, 1.0))
            return q, details

        # 左右匹配
        left_descs = descriptors[left_mask]
        right_descs = descriptors[right_mask]

        # BFMatcher 匹配
        matches = self.bf.knnMatch(left_descs, right_descs, k=2)

        # Lowe's ratio test
        good_matches = []
        for pair in matches:
            if len(pair) >= 2:
                m, n = pair[0], pair[1]
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)

        n_good = len(good_matches)
        match_ratio = n_good / max(len(matches), 1)
        details["good_matches"] = n_good
        details["match_ratio"] = match_ratio

        # --- 3.3 综合评分 ---
        if n_good == 0:
            return 0.1, details

        # 平均匹配距离 (越小越好)
        mean_dist = np.mean([m.distance for m in good_matches])
        # ORB Hamming 距离范围 [0, 256], 越小越好
        dist_quality = 1.0 - mean_dist / 128.0
        details["mean_match_distance"] = float(mean_dist)
        details["distance_quality"] = float(np.clip(dist_quality, 0.0, 1.0))

        # 特征点分布均匀性
        grid_size = 8
        grid = np.zeros((grid_size, grid_size))
        for kp in keypoints:
            gx = min(int(kp.pt[0] / w * grid_size), grid_size - 1)
            gy = min(int(kp.pt[1] / h * grid_size), grid_size - 1)
            grid[gy, gx] += 1
        occupied = np.sum(grid > 0)
        coverage = occupied / (grid_size * grid_size)
        details["feature_coverage"] = float(coverage)

        # Q_v 综合: 匹配质量 * 特征丰富度 * 分布均匀性
        feature_score = np.clip(n_kp / 500.0, 0.0, 1.0)
        q_visual = (
            0.45 * match_ratio +
            0.25 * dist_quality +
            0.20 * feature_score +
            0.10 * coverage
        )
        q_visual = float(np.clip(q_visual, 0.0, 1.0))

        self.logger.info(
            f"ORB features={n_kp}, matches={n_good}, ratio={match_ratio:.3f}, "
            f"dist={mean_dist:.1f} -> Q_v={q_visual:.4f}"
        )
        return q_visual, details
