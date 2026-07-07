"""
Places365 Scene Classifier
===========================
基于 Places365 预训练 ResNet18 的场景分类器。
将 365 个场景类别映射到 3 类：corridor / hall / outdoor。

用法:
    classifier = Places365SceneClassifier()
    scene = classifier.classify(image)
    scene, probs = classifier.classify_with_probs(image)
"""

import os
import json
import numpy as np
from typing import Dict, Tuple, Optional
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Stable download URL for Places365 pretrained ResNet18
PLACES365_URL = (
    "http://places2.csail.mit.edu/models_places365/resnet18_places365.pth"
)


class Places365SceneClassifier:
    """Places365 场景分类器"""

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    IMG_SIZE = 224

    def __init__(self, device: Optional[str] = None,
                 mapping_path: Optional[str] = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if mapping_path is None:
            mapping_path = os.path.join(
                os.path.dirname(__file__), "places365_scene_mapping.json"
            )
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.scene_mapping = json.load(f)

        self.transform = transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self) -> torch.nn.Module:
        """加载 Places365 预训练 ResNet18"""
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 365)

        state_dict = torch.hub.load_state_dict_from_url(
            PLACES365_URL,
            map_location=self.device,
            check_hash=False,
        )
        if "state_dict" in state_dict:
            sd = state_dict["state_dict"]
        else:
            sd = state_dict

        # Remove "module." prefix if present (from DataParallel)
        new_sd = {}
        for k, v in sd.items():
            new_sd[k.replace("module.", "")] = v

        model.load_state_dict(new_sd)
        return model

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """预处理图像"""
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        pil_img = Image.fromarray(image)
        tensor = self.transform(pil_img)
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def classify(self, image: np.ndarray) -> str:
        """分类场景类型 -> "corridor" | "hall" | "outdoor" """
        return self.classify_with_probs(image)[0]

    @torch.no_grad()
    def classify_with_probs(self, image: np.ndarray
                            ) -> Tuple[str, Dict[str, float]]:
        """分类并返回各类概率"""
        inp = self._preprocess(image)
        logits = self.model(inp)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs_365 = F.softmax(logits, dim=1).cpu().numpy()[0]

        # 聚合到 3 类
        scores = {"corridor": 0.0, "hall": 0.0, "outdoor": 0.0}
        mapped_total = 0.0
        for scene_type in ["corridor", "hall", "outdoor"]:
            for cid in self.scene_mapping.get(scene_type, []):
                if cid < len(probs_365):
                    scores[scene_type] += float(probs_365[cid])
                    mapped_total += float(probs_365[cid])

        if mapped_total > 0:
            for k in scores:
                scores[k] /= mapped_total

        scene = max(scores, key=scores.get)
        return scene, scores

    @torch.no_grad()
    def describe(self, image: np.ndarray) -> Dict:
        """完整描述：top-5 类别 + 聚合场景"""
        inp = self._preprocess(image)
        logits = self.model(inp)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        # 加载类别名称
        cat_file = os.path.join(
            os.path.dirname(__file__), "places365_categories.txt"
        )
        cat_names = {}
        if os.path.exists(cat_file):
            with open(cat_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) >= 2:
                        cat_names[int(parts[0])] = parts[1]

        top5_idx = np.argsort(probs)[-5:][::-1]
        top5 = []
        for idx in top5_idx:
            name = cat_names.get(int(idx), f"class_{idx}")
            top5.append({"category": name, "probability": float(probs[int(idx)])})

        scene, scene_probs = self.classify_with_probs(image)
        return {
            "scene_type": scene,
            "scene_probabilities": scene_probs,
            "top5_categories": top5,
        }


# ============================================================================
# 全局单例 + 便捷函数
# ============================================================================

_CLASSIFIER_INSTANCE = None


def get_places365_classifier() -> Places365SceneClassifier:
    """获取 Places365 分类器单例（延迟加载）"""
    global _CLASSIFIER_INSTANCE
    if _CLASSIFIER_INSTANCE is None:
        _CLASSIFIER_INSTANCE = Places365SceneClassifier()
    return _CLASSIFIER_INSTANCE


def classify_scene(image: np.ndarray) -> str:
    """快速场景分类"""
    return get_places365_classifier().classify(image)


def classify_scene_with_probs(image: np.ndarray
                              ) -> Tuple[str, Dict[str, float]]:
    """场景分类 + 概率"""
    return get_places365_classifier().classify_with_probs(image)
