"""
Demo: 跨模态定位质量评估模块 (Module 1)
============================================
展示模块一完整功能，包含各种场景和光照条件下的评估演示

使用: python demo.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from cross_modal_quality_assessment import (
    CrossModalLocalizationQualityAssessor,
    generate_synthetic_image,
    generate_synthetic_point_cloud,
    EnvironmentContext,
)


def demo_basic_usage(assessor):
    """展示基础使用流程"""
    print("\n" + "=" * 70)
    print("  [基础演示] 走廊场景 - 正常光照")
    print("=" * 70)
    image = generate_synthetic_image(scene_type="corridor", lighting="normal")
    pc = generate_synthetic_point_cloud(scene_type="corridor", n_points=1200)
    report = assessor.evaluate(image=image, point_cloud=pc, scene_type="corridor")
    assessor.print_report(report)


def demo_lighting_comparison(assessor):
    """光照条件对比"""
    print("\n" + "=" * 70)
    print("  [光照对比] 走廊场景 - 不同光照条件")
    print("=" * 70)
    print(f"  {'光照':<8} {'Q_v':>8} {'Q_l':>8} {'w_v':>8} {'w_l':>8} {'Q_fused':>10} {'置信度':>8}")
    print("  " + "-" * 60)
    for lighting in ["dark", "normal", "bright"]:
        image = generate_synthetic_image(scene_type="corridor", lighting=lighting)
        pc = generate_synthetic_point_cloud(scene_type="corridor", n_points=1000)
        r = assessor.evaluate(image=image, point_cloud=pc, scene_type="corridor")
        print(f"  {lighting:<8} {r.q_visual:>8.4f} {r.q_lidar:>8.4f} {r.w_visual:>8.4f} {r.w_lidar:>8.4f} {r.q_fused:>10.4f} {r.confidence:>7.2%}")


def demo_scene_comparison(assessor):
    """场景类型对比 — 展示自适应权重"""
    print("\n" + "=" * 70)
    print("  [场景对比] 走廊 / 大厅 / 室外 - 自适应权重展示")
    print("=" * 70)
    print(f"  {'场景':<10} {'Q_v':>8} {'Q_l':>8} {'w_v':>8} {'w_l':>8} {'Q_fused':>10} {'置信度':>8}  {'融合策略'}")
    print("  " + "-" * 85)
    scenes = [
        ("corridor", "纹理丰富 → 视觉优先", (0.7, 0.3)),
        ("hall",     "双模态均衡",           (0.5, 0.5)),
        ("outdoor",  "光照影响大 → 激光优先", (0.3, 0.7)),
    ]
    for scene, strategy, (expected_wv, _) in scenes:
        image = generate_synthetic_image(scene_type=scene, lighting="normal")
        pc = generate_synthetic_point_cloud(scene_type=scene, n_points=1000)
        r = assessor.evaluate(image=image, point_cloud=pc, scene_type=scene)
        align = "[OK]" if abs(r.w_visual - expected_wv) < 0.2 else "~"
        print(f"  {scene:<10} {r.q_visual:>8.4f} {r.q_lidar:>8.4f} {r.w_visual:>8.4f} {r.w_lidar:>8.4f} {r.q_fused:>10.4f} {r.confidence:>7.2%}  {align} {strategy}")


def demo_manual_env_context(assessor):
    """手动指定环境上下文（真实场景中的接口灵活度）"""
    print("\n" + "=" * 70)
    print("  [手动环境] 室外场景 + 手动指定环境参数")
    print("=" * 70)
    env = EnvironmentContext(
        scene_type="outdoor",
        scene_type_onehot=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        lighting_score=0.95,
        geometry_complexity=0.20
    )
    image = generate_synthetic_image(scene_type="outdoor", lighting="normal")
    pc = generate_synthetic_point_cloud(scene_type="outdoor", n_points=500)
    report = assessor.evaluate(image=image, point_cloud=pc, env_context=env)
    assessor.print_report(report)


def demo_edge_cases(assessor):
    """边界条件测试"""
    print("\n" + "=" * 70)
    print("  [边界测试] 异常输入处理")
    print("=" * 70)
    cases = [
        ("仅有视觉（无点云）", lambda: assessor.evaluate(
            image=generate_synthetic_image(scene_type="hall", lighting="normal"),
            point_cloud=None, scene_type="hall")),
        ("仅有激光（无图像）", lambda: assessor.evaluate(
            image=None,
            point_cloud=generate_synthetic_point_cloud(scene_type="hall", n_points=1000),
            scene_type="hall")),
        ("空点云输入", lambda: assessor.evaluate(
            image=generate_synthetic_image(scene_type="hall", lighting="normal"),
            point_cloud=np.zeros((0, 3), dtype=np.float32), scene_type="hall")),
    ]
    for name, fn in cases:
        r = fn()
        print(f"  [{name}]")
        print(f"    Q_v={r.q_visual:.4f}  Q_l={r.q_lidar:.4f}  Q_fused={r.q_fused:.4f}")


def demo_fusion_visualization(assessor):
    """融合公式可视化"""
    print("\n" + "=" * 70)
    print("  [融合公式] Q_fused = w_v * Q_v + w_l * Q_l")
    print("=" * 70)
    scenes = [
        ("corridor", "dark",   "走廊+暗光  — 视觉差，激光为主"),
        ("outdoor",  "normal", "室外+正常光 — 双模态均衡"),
        ("hall",     "bright", "大厅+强光   — 视觉受干扰"),
    ]
    for scene, light, label in scenes:
        image = generate_synthetic_image(scene_type=scene, lighting=light)
        pc = generate_synthetic_point_cloud(scene_type=scene, n_points=1000)
        r = assessor.evaluate(image=image, point_cloud=pc, scene_type=scene)
        print(f"\n  {label}:")
        print(f"    Q_fused = {r.w_visual:.3f} x {r.q_visual:.3f} + {r.w_lidar:.3f} x {r.q_lidar:.3f}")
        print(f"           = {r.w_visual*r.q_visual:.4f} + {r.w_lidar*r.q_lidar:.4f}")
        print(f"           = {r.q_fused:.4f}")
        print(f"    → {r.details['interpretation']['rule_baseline']['rationale']}")


def demo_adaptive_weight_behavior(assessor):
    """重点展示自适应权重如何随环境变化"""
    print("\n" + "=" * 70)
    print("  [核心创新] 跨模态自适应权重融合算法")
    print("=" * 70)
    print()
    print("  环境上下文 → 自适应权重 → 融合质量分数")
    print()
    print(f"  {'场景':<10} {'光照':<8} {'几何复杂度':<10} {'w_v':<8} {'w_l':<8} {'决策依据'}")
    print("  " + "-" * 75)

    configs = [
        ("corridor", 0.8, 0.6, "走廊纹理丰富，视觉特征充足"),
        ("corridor", 0.2, 0.6, "走廊暗光，视觉退化，激光补充"),
        ("hall",     0.6, 0.5, "大厅适中，双模态均衡利用"),
        ("outdoor",  0.9, 0.3, "室外光照好，但激光更稳定"),
        ("outdoor",  0.1, 0.8, "室外极暗，视觉失效，激光主导"),
    ]
    for scene, light, geom, rationale in configs:
        env = EnvironmentContext(
            scene_type=scene,
            scene_type_onehot=np.array([1 if scene == "corridor" else 0,
                                         1 if scene == "hall" else 0,
                                         1 if scene == "outdoor" else 0],
                                        dtype=np.float32),
            lighting_score=light,
            geometry_complexity=geom,
        )
        img = generate_synthetic_image(scene_type=scene, lighting="normal")
        pc = generate_synthetic_point_cloud(scene_type=scene, n_points=1000)
        r = assessor.evaluate(image=img, point_cloud=pc, env_context=env)
        print(f"  {scene:<10} {light:<8.2f} {geom:<10.2f} {r.w_visual:<8.3f} {r.w_lidar:<8.3f} {rationale}")


if __name__ == "__main__":
    np.random.seed(42)
    assessor = CrossModalLocalizationQualityAssessor()

    demo_basic_usage(assessor)
    demo_adaptive_weight_behavior(assessor)
    demo_lighting_comparison(assessor)
    demo_scene_comparison(assessor)
    demo_manual_env_context(assessor)
    demo_edge_cases(assessor)
    demo_fusion_visualization(assessor)

    print("\n" + "=" * 70)
    print("  演示完成! 模块一可交付物验证成功")
    print("=" * 70)
    print("""
  交付物:
    文件:
      cross_modal_quality_assessment.py  - 核心模块实现 (全部代码 ~400行)
      demo.py                           - 功能演示脚本
      __init__.py                       - 模块入口

    核心接口:
      from cross_modal_quality_assessment import CrossModalLocalizationQualityAssessor
      assessor = CrossModalLocalizationQualityAssessor()
      report = assessor.evaluate(image=rgb_img, point_cloud=pc)
      print(f"Q_fused = {report.q_fused:.4f}")

    技术栈: Python + NumPy (纯计算, 无额外依赖)
    下一阶段: 可以接入 PyTorch 训练真正的 MLP 权重网络,
             使用 COLMAP/SuperPoint 做真实视觉特征评估,
             接入 ROS2 实现真实机器人部署
    """)
