"""
 模块一：跨模态定位质量评估模块 (Cross-modal Localization Quality Assessment Module)
 ===============================================================================

 功能概述：
   给定多模态定位输入（视觉RGB + 激光点云），评估当前定位质量，
   并通过环境上下文感知的自适应权重融合，输出融合定位质量分数 Q_fused。

 流程：
   1. 视觉定位质量评估 (VisualLocalizationQualityScorer)
      输入: RGB图像 → 输出: Q_v ∈ [0, 1]
   2. 激光定位质量评估 (LiDARSelfQualityScorer)
      输入: 2D/3D点云 → 输出: Q_l ∈ [0, 1]
   3. 环境上下文感知 (EnvironmentContextEncoder)
      环境分类器: 走廊/大厅/室外
      光照评估器: 量化光照条件
      几何复杂度评估器: 量化场景几何复杂程度
   4. 自适应权重预测网络 (AdaptiveWeightNetwork)
      输入: 环境上下文特征 → 输出: 自适应融合权重 w_v, w_l
   5. 跨模态融合 (CrossModalFusion)
      Q_fused = w_v * Q_v + w_l * Q_l

 参考文献：
   [1] 项目计划_多模态定位质量感知导航.docx
   [2] 创新点1：跨模态自适应权重融合算法
"""
