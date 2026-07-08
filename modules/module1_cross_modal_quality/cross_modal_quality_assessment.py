import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field
import logging

# Places365 scene classifier (lazy-loaded singleton)
_CLASSIFIER_CACHE = [None]  # list to allow reassignment

def _get_scene_classifier():
    if _CLASSIFIER_CACHE[0] is None:
        try:
            from places365_classifier import get_places365_classifier
            _CLASSIFIER_CACHE[0] = get_places365_classifier()
        except Exception as e:
            _CLASSIFIER_CACHE[0] = False
    return _CLASSIFIER_CACHE[0] if _CLASSIFIER_CACHE[0] is not False else None


logging.basicConfig(level=logging.INFO,
                    format='[%(name)s] %(levelname)s: %(message)s')
logger = logging.getLogger('CrossModalQuality')

@dataclass
class EnvironmentContext:
    scene_type: str
    scene_type_onehot: np.ndarray
    lighting_score: float
    geometry_complexity: float
    raw_context_vector: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def to_feature_vector(self) -> np.ndarray:
        return np.concatenate([
            self.scene_type_onehot,
            [self.lighting_score],
            [self.geometry_complexity]
        ]).astype(np.float32)

@dataclass
class QualityReport:
    q_visual: float
    q_lidar: float
    q_fused: float
    w_visual: float
    w_lidar: float
    environment: EnvironmentContext
    confidence: float
    details: Dict = field(default_factory=dict)


class VisualLocalizationQualityScorer:
    def __init__(self):
        self.logger = logging.getLogger('VisualScorer')

    def evaluate(self, image: np.ndarray, env_context: EnvironmentContext) -> Tuple[float, Dict]:
        details = {}
        feature_richness = self._compute_feature_richness(image)
        details['feature_richness'] = float(feature_richness)
        sharpness = self._compute_sharpness(image)
        details['sharpness'] = float(sharpness)
        illumination_quality = self._compute_illumination_quality(image, env_context)
        details['illumination_quality'] = float(illumination_quality)
        texture_quality = self._compute_texture_quality(image)
        details['texture_quality'] = float(texture_quality)
        weights = self._get_domain_weights(env_context.scene_type)
        q_visual = np.clip(
            weights['feature'] * feature_richness +
            weights['sharpness'] * sharpness +
            weights['illumination'] * illumination_quality +
            weights['texture'] * texture_quality,
            0.0, 1.0
        )
        details['domain_weights'] = weights
        self.logger.info(f'\u89c6\u89c9\u8d28\u91cf\u8bc4\u4f30\u5b8c\u6210 | \u573a\u666f={env_context.scene_type} | Q_v={q_visual:.4f}')
        return float(q_visual), details

    def _compute_feature_richness(self, image: np.ndarray) -> float:
        gray = np.mean(image, axis=2).astype(np.float32)
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))
        h, w = gray.shape
        gx_pad = np.pad(gx, ((0, 0), (0, 1)), mode='edge')
        gy_pad = np.pad(gy, ((0, 1), (0, 0)), mode='edge')
        grad_mag = np.sqrt(gx_pad ** 2 + gy_pad ** 2)
        rich_ratio = np.mean(grad_mag > 30.0)
        return float(np.clip(rich_ratio * 2.0, 0.0, 1.0))

    def _compute_sharpness(self, image: np.ndarray) -> float:
        gray = np.mean(image, axis=2).astype(np.float32)
        lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
        var = np.var(lap)
        return float(np.clip(1.0 - np.exp(-var / 500.0), 0.0, 1.0))

    def _compute_illumination_quality(self, image: np.ndarray, env: EnvironmentContext) -> float:
        gray = np.mean(image, axis=2)
        mean_brightness = np.mean(gray) / 255.0
        std_brightness = np.std(gray) / 255.0
        brightness_quality = 1.0 - abs(mean_brightness - 0.5) * 2.0
        contrast_quality = min(std_brightness * 3.0, 1.0)
        consistency = 1.0 - abs(env.lighting_score - mean_brightness)
        q = 0.4 * brightness_quality + 0.3 * contrast_quality + 0.3 * consistency
        return float(np.clip(q, 0.0, 1.0))

    def _compute_texture_quality(self, image: np.ndarray) -> float:
        gray = np.mean(image, axis=2).astype(np.float32)
        h, w = gray.shape
        patches_h, patches_w = h // 8, w // 8
        texture_scores = []
        for i in range(patches_h):
            for j in range(patches_w):
                patch = gray[i*8:(i+1)*8, j*8:(j+1)*8]
                texture_scores.append(np.var(patch))
        mean_texture = np.mean(texture_scores) if texture_scores else 0
        return float(np.clip(1.0 - np.exp(-mean_texture / 300.0), 0.0, 1.0))

    def _get_domain_weights(self, scene_type: str) -> Dict[str, float]:
        weights_map = {
            'corridor': {'feature': 0.40, 'sharpness': 0.25, 'illumination': 0.20, 'texture': 0.15},
            'hall': {'feature': 0.25, 'sharpness': 0.20, 'illumination': 0.30, 'texture': 0.25},
            'outdoor': {'feature': 0.15, 'sharpness': 0.15, 'illumination': 0.45, 'texture': 0.25},
        }
        return weights_map.get(scene_type, weights_map['hall'])


class LiDARSelfQualityScorer:
    def __init__(self):
        self.logger = logging.getLogger('LiDARScorer')

    def evaluate(self, point_cloud: np.ndarray, env_context: EnvironmentContext) -> Tuple[float, Dict]:
        details = {}
        if point_cloud.shape[0] == 0:
            self.logger.warning('\u63a5\u6536\u5230\u7a7a\u70b9\u4e91')
            return 0.0, {'error': 'empty_point_cloud'}
        density = self._compute_density(point_cloud, env_context)
        details['density'] = float(density)
        geometric_richness = self._compute_geometric_richness(point_cloud)
        details['geometric_richness'] = float(geometric_richness)
        degradation_risk = self._detect_degradation(point_cloud, env_context)
        details['degradation_risk'] = float(degradation_risk)
        uniformity = self._compute_uniformity(point_cloud)
        details['uniformity'] = float(uniformity)
        weights = {
            'corridor': {'density': 0.20, 'geometric': 0.20, 'degradation': 0.45, 'uniformity': 0.15},
            'hall': {'density': 0.25, 'geometric': 0.30, 'degradation': 0.30, 'uniformity': 0.15},
            'outdoor': {'density': 0.35, 'geometric': 0.25, 'degradation': 0.15, 'uniformity': 0.25},
        }
        w = weights.get(env_context.scene_type, weights['hall'])
        details['domain_weights'] = w
        q_lidar = np.clip(
            w['density'] * density +
            w['geometric'] * geometric_richness +
            w['degradation'] * (1.0 - degradation_risk) +
            w['uniformity'] * uniformity,
            0.0, 1.0
        )
        self.logger.info(f'\u6fc0\u5149\u8d28\u91cf\u8bc4\u4f30\u5b8c\u6210 | \u573a\u666f={env_context.scene_type} | Q_l={q_lidar:.4f}')
        return float(q_lidar), details

    def _compute_density(self, pc: np.ndarray, env: EnvironmentContext) -> float:
        n_points = pc.shape[0]
        ranges = np.ptp(pc, axis=0)
        if np.any(ranges < 1e-6):
            ranges[ranges < 1e-6] = 1.0
        volume = np.prod(ranges[:2]) * (ranges[2] if pc.shape[1] > 2 else 1.0)
        actual_density = n_points / max(volume, 1.0)
        thresholds = {'corridor': 50.0, 'hall': 30.0, 'outdoor': 20.0}
        threshold = thresholds.get(env.scene_type, 30.0)
        return float(np.clip(1.0 - np.exp(-actual_density / threshold), 0.0, 1.0))

    def _compute_geometric_richness(self, pc: np.ndarray) -> float:
        if pc.shape[0] < 10:
            return 0.0
        mean = np.mean(pc[:, :3], axis=0)
        centered = pc[:, :3] - mean
        cov = centered.T @ centered / pc.shape[0]
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        e_norm = eigenvalues / np.sum(eigenvalues)
        entropy = -np.sum(e_norm * np.log(e_norm + 1e-10)) / np.log(3)
        return float(np.clip(entropy, 0.0, 1.0))

    def _detect_degradation(self, pc: np.ndarray, env: EnvironmentContext) -> float:
        if pc.shape[0] < 20:
            return 1.0
        mean = np.mean(pc[:, :3], axis=0)
        centered = pc[:, :3] - mean
        cov = centered.T @ centered / pc.shape[0]
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        e_norm = eigenvalues / np.sum(eigenvalues)
        degeneracy = e_norm[0]
        scene_prior = {'corridor': 0.6, 'hall': 0.3, 'outdoor': 0.2}
        prior = scene_prior.get(env.scene_type, 0.3)
        return float(np.clip(0.7 * degeneracy + 0.3 * prior, 0.0, 1.0))

    def _compute_uniformity(self, pc: np.ndarray) -> float:
        if pc.shape[0] < 20:
            return 0.0
        grid_size = 20
        mins = np.min(pc[:, :2], axis=0)
        maxs = np.max(pc[:, :2], axis=0)
        ranges = maxs - mins
        ranges[ranges < 1e-6] = 1.0
        idx = np.floor((pc[:, :2] - mins) / ranges * (grid_size - 1)).astype(int)
        idx = np.clip(idx, 0, grid_size - 1)
        grid = np.zeros((grid_size, grid_size))
        np.add.at(grid, (idx[:, 0], idx[:, 1]), 1)
        occupied = grid > 0
        if np.sum(occupied) == 0:
            return 0.0
        occupied_counts = grid[occupied]
        cv = np.std(occupied_counts) / (np.mean(occupied_counts) + 1e-10)
        return float(np.clip(np.exp(-cv), 0.0, 1.0))

class EnvironmentContextEncoder:
    SCENE_TYPES = ['corridor', 'hall', 'outdoor']
    SCENE_TYPE_MAP = {s: i for i, s in enumerate(SCENE_TYPES)}

    def __init__(self, use_places365: bool = True):
        self.logger = logging.getLogger('EnvEncoder')
        self.use_places365 = use_places365

    def encode(self, image=None, point_cloud=None,
               scene_type=None, lighting_score=None, geometry_complexity=None):
        if scene_type is not None:
            scene_type = scene_type.lower()
            assert scene_type in self.SCENE_TYPES, f"scene_type must be {self.SCENE_TYPES}"
        if scene_type is None:
            scene_type = self._classify_scene(image, point_cloud)
        if lighting_score is None:
            lighting_score = self._estimate_lighting(image)
        if geometry_complexity is None:
            geometry_complexity = self._estimate_geometry_complexity(point_cloud)
        onehot = np.zeros(len(self.SCENE_TYPES), dtype=np.float32)
        onehot[self.SCENE_TYPE_MAP[scene_type]] = 1.0
        ctx = EnvironmentContext(
            scene_type=scene_type,
            scene_type_onehot=onehot,
            lighting_score=float(np.clip(lighting_score or 0.7, 0.0, 1.0)),
            geometry_complexity=float(np.clip(geometry_complexity or 0.5, 0.0, 1.0))
        )
        return ctx

    def _classify_scene(self, image, point_cloud):
        # Try Places365 first
        if self.use_places365 and image is not None:
            classifier = _get_scene_classifier()
            if classifier is not None:
                try:
                    scene = classifier.classify(image)
                    self.logger.info("Places365 classified: " + scene)
                    return scene
                except Exception as e:
                    self.logger.warning("Places365 failed: " + str(e))
        # Fallback: pixel-based heuristic
        if image is not None:
            h, w = image.shape[:2]
            gray = np.mean(image, axis=2)
            upper_half = gray[:h//2, :]
            sky_ratio = np.mean(upper_half > 200) if np.max(gray) > 200 else 0.0
            center = gray[h//4:3*h//4, w//4:3*w//4]
            texture_var = np.var(center)
            if sky_ratio > 0.15:
                return 'outdoor'
            elif texture_var < 500:
                return 'corridor'
            else:
                return 'hall'
        return 'hall'

    def _estimate_lighting(self, image):
        if image is None:
            return 0.7
        gray = np.mean(image, axis=2) / 255.0
        mean_brightness = np.mean(gray)
        if mean_brightness < 0.15:
            return max(mean_brightness * 3.0, 0.0)
        elif mean_brightness > 0.9:
            return max((1.0 - mean_brightness) * 10.0, 0.0)
        else:
            return 1.0 - abs(mean_brightness - 0.5) * 1.5

    def _estimate_geometry_complexity(self, point_cloud):
        if point_cloud is None or point_cloud.shape[0] < 10:
            return 0.5
        pc = point_cloud[:, :3]
        mean = np.mean(pc, axis=0)
        centered = pc - mean
        cov = centered.T @ centered / pc.shape[0]
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        e_norm = eigenvalues / np.sum(eigenvalues)
        entropy = -np.sum(e_norm * np.log(e_norm + 1e-10)) / np.log(3)
        return float(np.clip(entropy, 0.0, 1.0))


class AdaptiveWeightNetwork:
    def __init__(self, pretrained: bool = False):
        self.logger = logging.getLogger('WeightNetwork')
        self.params = self._heuristic_weights()
        if pretrained:
            self.load_trained_weights()

    def _heuristic_weights(self):
        # Knowledge-injected weights: corridor->vision, outdoor->LiDAR, hall->balanced
        W1 = np.array([0.5, 0.5, 0.5, 0.5, -0.30000001192092896, -0.30000001192092896, -0.30000001192092896, -0.30000001192092896, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20000000298023224, 0.20000000298023224, 0.20000000298023224, 0.20000000298023224, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.30000001192092896, -0.30000001192092896, -0.30000001192092896, -0.30000001192092896, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30000001192092896, 0.30000001192092896, 0.30000001192092896, 0.30000001192092896, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30000001192092896, 0.30000001192092896, 0.30000001192092896, 0.30000001192092896]).reshape(5, 16).astype(np.float32)
        b1 = np.zeros(16, dtype=np.float32)
        W2 = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]).reshape(16, 8).astype(np.float32)
        b2 = np.zeros(8, dtype=np.float32)
        W3 = np.array([0.4000000059604645, -0.20000000298023224, 0.20000000298023224, -0.10000000149011612, -0.30000001192092896, 0.4000000059604645, -0.10000000149011612, 0.20000000298023224, 0.20000000298023224, -0.10000000149011612, 0.10000000149011612, -0.10000000149011612, -0.10000000149011612, 0.20000000298023224, -0.10000000149011612, 0.10000000149011612]).reshape(8, 2).astype(np.float32)
        b3 = np.array([0.0, 0.0], dtype=np.float32)
        return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

    def set_manual_weights(self, w_v: float):
        """Override adaptive weights for testing"""
        self._manual_weights = (float(w_v), float(1.0 - w_v))
        self._use_manual = True

    def clear_manual_weights(self):
        self._use_manual = False

    def load_trained_weights(self, path=None):
        import os
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "trained_weights.npz")
        try:
            data = np.load(path)
            self.params = {k: data[k] for k in ["W1","b1","W2","b2","W3","b3"]}
            self.logger.info("Loaded trained weights from " + path)
            return True
        except Exception as e:
            self.logger.warning("Failed to load trained weights: " + str(e))
            return False

    def predict(self, context_vector: np.ndarray) -> Tuple[float, float]:
        if hasattr(self, "_use_manual") and self._use_manual:
            return self._manual_weights
        x = context_vector.astype(np.float32)
        h1 = x @ self.params["W1"] + self.params["b1"]
        h1 = np.maximum(h1, 0)
        h2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.maximum(h2, 0)
        logits = h2 @ self.params["W3"] + self.params["b3"]
        exp = np.exp(logits - np.max(logits))
        weights = exp / np.sum(exp)
        return float(weights[0]), float(weights[1])

    def get_knowledge_rules(self):
        return {
            "corridor": {
                "rule": "corridor: visual texture rich, favor vision",
                "w_v": 0.70, "w_l": 0.30,
                "rationale": "corridor has rich wall/floor texture, visual localization performs well"
            },
            "hall": {
                "rule": "hall: balanced modality usage",
                "w_v": 0.55, "w_l": 0.45,
                "rationale": "hall has moderate space, both vision and LiDAR have advantages"
            },
            "outdoor": {
                "rule": "outdoor: LiDAR primary, vision secondary",
                "w_v": 0.30, "w_l": 0.70,
                "rationale": "outdoor LiDAR/GPS more stable, vision affected by lighting"
            },
        }

    def interpret(self, context: EnvironmentContext):
        rule = self.get_knowledge_rules().get(context.scene_type, {})
        w_v, w_l = self.predict(context.to_feature_vector())
        return {
            "scene_type": context.scene_type,
            "lighting": context.lighting_score,
            "geometry": context.geometry_complexity,
            "predicted_weights": {"w_v": w_v, "w_l": w_l},
            "rule_baseline": rule,
            "deviation": {
                "w_v": w_v - rule.get("w_v", 0.5),
                "w_l": w_l - rule.get("w_l", 0.5)
            }
        }


class CrossModalLocalizationQualityAssessor:
    def __init__(self, pretrained_weights: bool = False, use_places365: bool = True):
        self.logger = logging.getLogger('CrossModalAssessor')
        self.visual_scorer = VisualLocalizationQualityScorer()
        self.lidar_scorer = LiDARSelfQualityScorer()
        self.env_encoder = EnvironmentContextEncoder(use_places365=use_places365)
        self.weight_network = AdaptiveWeightNetwork(pretrained=pretrained_weights)

    def evaluate(self,
                 image: Optional[np.ndarray] = None,
                 point_cloud: Optional[np.ndarray] = None,
                 env_context: Optional[EnvironmentContext] = None,
                 scene_type: Optional[str] = None,
                 lighting_score: Optional[float] = None,
                 geometry_complexity: Optional[float] = None) -> QualityReport:
        if env_context is None:
            env_context = self.env_encoder.encode(
                image=image, point_cloud=point_cloud,
                scene_type=scene_type,
                lighting_score=lighting_score,
                geometry_complexity=geometry_complexity
            )
        q_v, visual_details = self.visual_scorer.evaluate(image, env_context) if image is not None else (0.5, {"note": "no_image"})
        q_l, lidar_details = self.lidar_scorer.evaluate(point_cloud, env_context) if point_cloud is not None else (0.5, {"note": "no_point_cloud"})
        w_v, w_l = self.weight_network.predict(env_context.to_feature_vector())
        q_fused = w_v * q_v + w_l * q_l
        quality_diff = abs(q_v - q_l)
        confidence = 1.0 - quality_diff * 0.5
        interpretation = self.weight_network.interpret(env_context)
        report = QualityReport(
            q_visual=float(q_v), q_lidar=float(q_l), q_fused=float(q_fused),
            w_visual=float(w_v), w_lidar=float(w_l),
            environment=env_context, confidence=float(confidence),
            details={
                "visual_details": visual_details,
                "lidar_details": lidar_details,
                "interpretation": interpretation,
                "fusion_formula": f"Q_fused = {w_v:.4f} * {q_v:.4f} + {w_l:.4f} * {q_l:.4f} = {q_fused:.4f}"
            }
        )
        self.logger.info(f"评估完成: 场景={env_context.scene_type} Q_fused={q_fused:.4f}")
        return report

    def print_report(self, report: QualityReport):
        env = report.environment
        interp = report.details["interpretation"]
        print()
        print("=" * 70)
        print("  Cross-modal Localization Quality Assessment Report")
        print("=" * 70)
        print(f"  Location: Scene={env.scene_type}, Lighting={env.lighting_score:.3f}, Geometry={env.geometry_complexity:.3f}")
        print(f"  Visual Q_v: {report.q_visual:.4f}  |  LiDAR Q_l: {report.q_lidar:.4f}")
        print(f"  Adaptive Weights: w_v={report.w_visual:.4f}, w_l={report.w_lidar:.4f}")
        print(f"  Rule: {interp['rule_baseline'].get('rationale', '')}")
        print(f"  Fused Quality Q_fused = {report.q_fused:.4f}")
        print(f"  Confidence: {report.confidence:.2%}")
        if report.q_fused >= 0.8:
            level = "GREEN - Excellent quality, safe for navigation"
        elif report.q_fused >= 0.6:
            level = "YELLOW - Acceptable quality, navigate with caution"
        elif report.q_fused >= 0.4:
            level = "ORANGE - Low quality, reduce speed or use alternate source"
        else:
            level = "RED - Unreliable, switch localization strategy"
        print(f"  Grade: {level}")
        print("=" * 70)
        print()


def generate_synthetic_image(scene_type="hall", lighting="normal", size=(240, 320)):
    import numpy as np
    h, w = size
    if scene_type == "corridor":
        img = np.ones((h, w, 3), dtype=np.uint8) * 180
        wall_width = w // 6
        img[:, :wall_width, :] = 160
        img[:, -wall_width:, :] = 160
        for y in range(0, h, 20):
            img[y:y+2, wall_width:-wall_width, :] = 140
        img[:h//4, wall_width:-wall_width, :] = 220
    elif scene_type == "outdoor":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:h//2, :, 0] = 135
        img[:h//2, :, 1] = 206
        img[:h//2, :, 2] = 235
        img[h//2:, :, :] = 120
        for x_offset in range(0, w, 40):
            b_height = h // 3 + np.random.randint(-20, 20)
            img[h//2-b_height:h//2, x_offset:x_offset+30, :] = 100
    else:
        img = np.ones((h, w, 3), dtype=np.uint8) * 200
        img[3*h//4:, :, :] = 160
        for x in range(w//4, 3*w//4, 30):
            img[h//4:h//2, x:x+20, 0] = 200
            img[h//4:h//2, x:x+20, 1] = 220
            img[h//4:h//2, x:x+20, 2] = 255
    if lighting == "dark":
        img = (img * 0.3).astype(np.uint8)
    elif lighting == "bright":
        img = np.clip(img * 1.3, 0, 255).astype(np.uint8)
    return img


def generate_synthetic_point_cloud(scene_type="hall", n_points=1000, noise_level=0.02):
    import numpy as np
    if scene_type == "corridor":
        x = np.random.uniform(0, 20, n_points)
        y = np.random.uniform(-2, 2, n_points)
        z = np.random.uniform(-1, 3, n_points)
        n_wall = n_points // 3
        y[:n_wall] = np.random.choice([-2.0, 2.0], n_wall) + np.random.randn(n_wall) * 0.1
    elif scene_type == "outdoor":
        x = np.random.uniform(-30, 30, n_points)
        y = np.random.uniform(-30, 30, n_points)
        z = np.random.uniform(-2, 10, n_points)
        n_ground = n_points // 2
        z[:n_ground] = np.random.randn(n_ground) * 0.05
    else:
        x = np.random.uniform(-10, 10, n_points)
        y = np.random.uniform(-10, 10, n_points)
        z = np.random.uniform(-1, 5, n_points)
        n_ground = n_points // 3
        z[:n_ground] = np.random.randn(n_ground) * 0.05
    pc = np.stack([x, y, z], axis=1)
    pc += np.random.randn(*pc.shape) * noise_level
    return pc.astype(np.float32)
