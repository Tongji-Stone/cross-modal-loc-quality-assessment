"""
Places365 场景分类器 - 演示脚本
用法: python demo_places365.py
"""
import sys, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from places365_classifier import get_places365_classifier
from cross_modal_quality_assessment import (
    CrossModalLocalizationQualityAssessor,
    generate_synthetic_image,
)


def demo_classifier_basics():
    """展示 Places365 分类器基础功能"""
    print("=" * 70)
    print("  Places365 场景分类器演示")
    print("=" * 70)
    
    classifier = get_places365_classifier()
    
    # 用真实风格图片测试 (synthetic images)
    print("\n  [合成图像测试]")
    for scene in ["corridor", "hall", "outdoor"]:
        for lighting in ["dark", "normal", "bright"]:
            img = generate_synthetic_image(scene_type=scene, lighting=lighting)
            s, probs = classifier.classify_with_probs(img)
            print(f"    真实={scene:<10} 光照={lighting:<8} -> 分类={s:<10}  "
                  f"(corridor={probs['corridor']:.2f} hall={probs['hall']:.2f} outdoor={probs['outdoor']:.2f})")
    
    # 展示 top-5 类别
    print("\n  [Top-5 类别示例 - 合成室外图]")
    img = generate_synthetic_image(scene_type="outdoor", lighting="normal")
    desc = classifier.describe(img)
    print(f"    聚合结果: {desc['scene_type']}")
    for i, item in enumerate(desc["top5_categories"], 1):
        print(f"    #{i} {item['category']:30s} {item['probability']:.4f}")


def demo_integrated_quality_assessment():
    """展示集成后的质量评估流程"""
    print("\n" + "=" * 70)
    print("  集成评估: Places365 场景分类 + 自适应融合")
    print("=" * 70)
    
    # 使用 Places365 (自动场景识别)
    assessor = CrossModalLocalizationQualityAssessor(use_places365=True)
    
    print("\n  测试 3 种场景 + 2 种光照条件:\n")
    print(f"  {'场景':<12} {'光照':<8} {'分类结果':<12} {'w_v':>6} {'w_l':>6} {'Q_fused':>8} {'置信度':>6}")
    print("  " + "-" * 62)
    
    for scene in ["corridor", "hall", "outdoor"]:
        for lighting in ["dark", "bright"]:
            img = generate_synthetic_image(scene_type=scene, lighting=lighting)
            pc = np.random.randn(800, 3).astype(np.float32)
            r = assessor.evaluate(image=img, point_cloud=pc)
            print(f"  {scene:<12} {lighting:<8} {r.environment.scene_type:<12} "
                  f"{r.w_visual:>6.3f} {r.w_lidar:>6.3f} {r.q_fused:>8.4f} {r.confidence:>5.0%}")
    
    # 对比: 不使用 Places365
    print("\n  对比: 不使用 Places365 (像素回退):\n")
    assessor_fallback = CrossModalLocalizationQualityAssessor(use_places365=False)
    for scene in ["corridor", "hall", "outdoor"]:
        img = generate_synthetic_image(scene_type=scene, lighting="normal")
        pc = np.random.randn(800, 3).astype(np.float32)
        r = assessor_fallback.evaluate(image=img, point_cloud=pc, scene_type=scene)
        print(f"  {scene:<12} (手动指定)           w_v={r.w_visual:.3f} w_l={r.w_lidar:.3f} Q_fused={r.q_fused:.4f}")


def demo_manual_override():
    """手动指定环境上下文"""
    print("\n" + "=" * 70)
    print("  手动指定环境上下文 (绕过分类器)")
    print("=" * 70)
    
    assessor = CrossModalLocalizationQualityAssessor(use_places365=True)
    
    # 直接提供 EnvironmentContext
    from cross_modal_quality_assessment import EnvironmentContext
    
    configs = [
        ("corridor", 0.8, 0.6, "走廊纹理丰富"),
        ("corridor", 0.2, 0.6, "走廊暗光"),
        ("outdoor", 0.9, 0.3, "室外好光"),
        ("outdoor", 0.1, 0.8, "室外极暗"),
    ]
    
    for scene, light, geom, label in configs:
        env = EnvironmentContext(
            scene_type=scene,
            scene_type_onehot=np.array([
                1 if scene == "corridor" else 0,
                1 if scene == "hall" else 0,
                1 if scene == "outdoor" else 0,
            ], dtype=np.float32),
            lighting_score=light,
            geometry_complexity=geom,
        )
        img = generate_synthetic_image(scene_type=scene, lighting="normal")
        pc = np.random.randn(800, 3).astype(np.float32)
        r = assessor.evaluate(image=img, point_cloud=pc, env_context=env)
        print(f"  {label:<16} w_v={r.w_visual:.3f} w_l={r.w_lidar:.3f} Q_fused={r.q_fused:.4f}")


if __name__ == "__main__":
    np.random.seed(42)
    demo_classifier_basics()
    demo_integrated_quality_assessment()
    demo_manual_override()
    
    print("\n" + "=" * 70)
    print("  演示完成! 模块文件清单:")
    print("  " + "-" * 66)
    print("    cross_modal_quality_assessment.py  - 核心模块")
    print("    places365_classifier.py            - Places365 场景分类器")
    print("    places365_scene_mapping.json       - 场景类别映射")
    print("    places365_categories.txt           - 365 个场景类别列表")
    print("    demo.py                            - 基础演示")
    print("    demo_places365.py                  - Places365 集成演示")
    print("  " + "-" * 66)
    print("  下一阶段可以:")
    print("    1. 用真实图片替换合成图测试分类效果")
    print("    2. 接入 Open3D ICP 替换激光评估")
    print("    3. 接入 ORB-SLAM 替换视觉评估")
    print("    4. 训练 MLP 权重网络 (真数据)")
    print("=" * 70)
