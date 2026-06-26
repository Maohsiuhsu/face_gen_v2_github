#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face de-identification / anonymization evaluation script.

主要用途：
1. source/GT vs generated/pred 配對評估
2. 同時計算去識別化、影像品質、屬性保留與真假臉檢測指標

建議指標解讀：
- ARCFACE_SIM ↓：越低越去識別化
- MP_FACE_DET_RATE ↑：MediaPipe 生成臉可偵測率，越高越好，適合放主表
- PRED_FACE_DET_RATE：ArcFace/InsightFace 生成臉偵測率，較適合做診斷指標
- LANDMARK_L1 ↓：姿態/幾何差異，越低越保留 source 姿態結構
- ATTR_AGE_MAE ↓ / GENDER_MATCH ↑ / EMOTION_MATCH ↑：非身份屬性保留
- FAKE_PROB_MEAN ↓ / PASS_AS_REAL_RATE ↑：生成圖越不像 fake 越好
- FID/KID ↓、IS ↑：分布品質
- LPIPS：與 source 差異，去識別化任務不能單純越低越好，需搭配 ArcFace 與視覺品質解讀
"""

import os
import re
import csv
import sys
import argparse
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import torch

# InsightFace / onnxruntime 在不同 Linux/Windows 版本的 preload_dlls 支援不一致。
# 原本直接呼叫 ort.preload_dlls(directory="") 可能會讓 formosa 環境啟動時就中斷；
# 這裡改成可用就載入，不可用就略過，不影響後續 ArcFace 初始化。
try:
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except TypeError:
            ort.preload_dlls(directory="")
except Exception as e:
    print(f"[Warning] onnxruntime preload_dlls 略過: {e}")

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VALID_EXT


def extract_key(filename: str, prefix_regex: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(prefix_regex, stem)
    if m:
        return m.group(1) if m.groups() else m.group(0)
    return stem


def safe_mean(values: List[float]) -> float:
    arr = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(arr)) if len(arr) else -1.0


def fmt(v: float) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) and np.isfinite(v) and v >= 0 else "N/A"


def metric_valid(v) -> bool:
    return isinstance(v, (int, float)) and np.isfinite(v) and v >= 0


def print_metric(results: Dict[str, float], key: str, desc: str = "", prefix: str = "") -> None:
    value = results.get(key, -1.0)
    if not metric_valid(value):
        return
    tail = f"  {desc}" if desc else ""
    print(f"{prefix}{key:<27}: {fmt(value)}{tail}")


def parse_id_models(id_models: str):
    if not id_models:
        return []
    return [m.strip().lower() for m in id_models.split(",") if m.strip()]


class PairedFaceDataset(Dataset):
    """Pair source/GT and generated images.

    match_mode:
      exact  : 00000.png <-> 00000.png
      prefix : 00000.png <-> 00000__style_train_xxxxx.png
      sorted : pair by sorted order
      auto   : exact first; if no exact pair, fallback to prefix
    """

    def __init__(
        self,
        gt_root: str,
        pred_root: str,
        img_size: int = 512,
        match_mode: str = "auto",
        prefix_regex: str = r"^([0-9]+)",
        include_all_preds: bool = False,
        max_pairs: int = 0,
    ):
        self.gt_root = gt_root
        self.pred_root = pred_root
        self.match_mode = match_mode
        self.prefix_regex = prefix_regex
        self.include_all_preds = include_all_preds
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

        if not os.path.isdir(gt_root):
            raise FileNotFoundError(f"找不到 GT/source 資料夾: {gt_root}")
        if not os.path.isdir(pred_root):
            raise FileNotFoundError(f"找不到 generated/pred 資料夾: {pred_root}")

        gt_files = sorted([f for f in os.listdir(gt_root) if is_image_file(f)])
        pred_files = sorted([f for f in os.listdir(pred_root) if is_image_file(f)])
        if not gt_files:
            raise RuntimeError(f"GT/source 資料夾沒有圖片: {gt_root}")
        if not pred_files:
            raise RuntimeError(f"generated/pred 資料夾沒有圖片: {pred_root}")

        self.pairs: List[Tuple[str, str]] = []

        if match_mode == "sorted":
            n = min(len(gt_files), len(pred_files))
            self.pairs = [(os.path.join(gt_root, gt_files[i]), os.path.join(pred_root, pred_files[i])) for i in range(n)]
        else:
            exact_map = {os.path.splitext(f)[0]: f for f in pred_files}
            prefix_map: Dict[str, List[str]] = {}
            for f in pred_files:
                prefix_map.setdefault(extract_key(f, prefix_regex), []).append(f)

            for gt_f in gt_files:
                gt_stem = os.path.splitext(gt_f)[0]
                chosen: List[str] = []

                if match_mode in ["exact", "auto"] and gt_stem in exact_map:
                    chosen = [exact_map[gt_stem]]

                if not chosen and match_mode in ["prefix", "auto"]:
                    key = extract_key(gt_f, prefix_regex)
                    if key in prefix_map:
                        chosen = prefix_map[key] if include_all_preds else [prefix_map[key][0]]

                for pred_f in chosen:
                    self.pairs.append((os.path.join(gt_root, gt_f), os.path.join(pred_root, pred_f)))

        self.pairs = sorted(self.pairs, key=lambda x: (os.path.basename(x[0]), os.path.basename(x[1])))
        if max_pairs and max_pairs > 0:
            self.pairs = self.pairs[:max_pairs]
        if not self.pairs:
            raise RuntimeError("找不到可配對圖片。若 generated 檔名像 00000__style_train_xxx.png，請用 --match_mode prefix 或 auto。")

        print(f"--> 成功建立 {len(self.pairs)} 組配對")
        for gt, pred in self.pairs[:5]:
            print(f"  GT: {os.path.basename(gt)}  <->  Pred: {os.path.basename(pred)}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        gt_path, pred_path = self.pairs[idx]
        gt = Image.open(gt_path).convert("RGB")
        pred = Image.open(pred_path).convert("RGB")
        return self.transform(gt), self.transform(pred), gt_path, pred_path


class FullReferenceMetrics:
    def __init__(self, device: str):
        self.device = device
        self.enabled = True
        try:
            from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure, LearnedPerceptualImagePatchSimilarity
            self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
            try:
                self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
                self.lpips_minus_one = False
            except TypeError:
                self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex").to(device)
                self.lpips_minus_one = True
        except Exception as e:
            print(f"[Warning] PSNR/SSIM/LPIPS 載入失敗，已跳過: {e}")
            self.enabled = False

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        self.psnr.update(pred, gt)
        self.ssim.update(pred, gt)
        if self.lpips_minus_one:
            self.lpips.update(pred * 2 - 1, gt * 2 - 1)
        else:
            self.lpips.update(pred, gt)

    def compute(self) -> Dict[str, float]:
        if not self.enabled:
            return {"PSNR": -1.0, "SSIM": -1.0, "LPIPS": -1.0}
        return {
            "PSNR": float(self.psnr.compute().item()),
            "SSIM": float(self.ssim.compute().item()),
            "LPIPS": float(self.lpips.compute().item()),
        }


class DistributionMetrics:
    def __init__(self, device: str, n_pairs: int, skip: bool):
        self.enabled = False
        self.device = device
        if skip or n_pairs <= 2:
            print("[Info] FID/KID/IS 已跳過")
            return
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
            from torchmetrics.image.kid import KernelInceptionDistance
            from torchmetrics.image.inception import InceptionScore
            subset_size = max(2, min(50, n_pairs))
            splits = max(1, min(10, n_pairs))
            self.fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
            self.kid = KernelInceptionDistance(subset_size=subset_size, normalize=True).to(device)
            self.iscore = InceptionScore(normalize=True, splits=splits).to(device)
            self.enabled = True
        except Exception as e:
            print(f"[Warning] FID/KID/IS 載入失敗，已跳過: {e}")

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        self.fid.update(gt, real=True)
        self.fid.update(pred, real=False)
        self.kid.update(gt, real=True)
        self.kid.update(pred, real=False)
        self.iscore.update(pred)

    def compute(self) -> Dict[str, float]:
        if not self.enabled:
            return {"FID": -1.0, "KID": -1.0, "IS_MEAN": -1.0, "IS_STD": -1.0}
        is_mean, is_std = self.iscore.compute()
        return {
            "FID": float(self.fid.compute().item()),
            "KID": float(self.kid.compute()[0].item()),
            "IS_MEAN": float(is_mean.item()),
            "IS_STD": float(is_std.item()),
        }


class ClipSimilarityMetric:
    def __init__(self, device: str, model_name: str, local_only: bool, skip: bool):
        self.enabled = False
        self.scores: List[float] = []
        self.device = device
        if skip:
            return
        try:
            from transformers import CLIPModel, CLIPImageProcessor
            if local_only or os.path.isdir(model_name):
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                local_only = True
            kwargs = {"local_files_only": local_only}
            if os.path.isdir(model_name):
                has_bin = os.path.isfile(os.path.join(model_name, "pytorch_model.bin"))
                has_safe = os.path.isfile(os.path.join(model_name, "model.safetensors"))
                if has_bin and not has_safe:
                    kwargs["use_safetensors"] = False
            try:
                self.model = CLIPModel.from_pretrained(model_name, **kwargs).eval().to(device)
            except TypeError:
                kwargs.pop("use_safetensors", None)
                self.model = CLIPModel.from_pretrained(model_name, **kwargs).eval().to(device)
            self.processor = CLIPImageProcessor.from_pretrained(model_name, local_files_only=local_only)
            self.enabled = True
            print(f"CLIP 載入完成: {model_name}")
        except Exception as e:
            print(f"[Warning] CLIP 載入失敗，已跳過: {e}")

    @torch.no_grad()
    def _encode(self, imgs: torch.Tensor) -> torch.Tensor:
        pil = [transforms.ToPILImage()(x.detach().cpu()) for x in imgs]
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        # Some transformers versions / local CLIP snapshots may return
        # BaseModelOutputWithPooling instead of a tensor from get_image_features.
        # Use the vision backbone explicitly and extract pooler_output robustly.
        outputs = self.model.vision_model(**inputs)
        feat = getattr(outputs, "pooler_output", None)
        if feat is None and isinstance(outputs, (tuple, list)) and len(outputs) > 1:
            feat = outputs[1]
        if feat is None:
            raise RuntimeError("CLIP vision_model did not return pooler_output.")

        if hasattr(self.model, "visual_projection") and self.model.visual_projection is not None:
            feat = self.model.visual_projection(feat)

        return F.normalize(feat, dim=1)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        pred_f = self._encode(pred)
        gt_f = self._encode(gt)
        sim = F.cosine_similarity(pred_f, gt_f, dim=1)
        self.scores.extend(sim.detach().cpu().tolist())

    def compute(self) -> Dict[str, float]:
        return {"CLIP_SIM": safe_mean(self.scores) if self.enabled else -1.0}



class NIQEMetricWrapper:
    """Original-compatible NIQE wrapper supporting auto/basicsr/pyiqa/npz backends."""
    def __init__(self, device="cuda", backend="auto", npz_path=None):
        self.device = device
        self.backend = backend
        self.metric = None
        self.calculate_niqe = None
        self.npz_path = npz_path
        self.mu_pris_param = None
        self.cov_pris_param = None

        if backend in ["auto", "npz"]:
            if npz_path and os.path.isfile(npz_path):
                self._load_npz_params(npz_path)
                self.backend = "npz"
                print(f"NIQE 使用 backend: standalone npz ({npz_path})")
                return
            if backend == "npz":
                raise FileNotFoundError(f"找不到 NIQE npz: {npz_path}")

        if backend in ["auto", "basicsr"]:
            try:
                from basicsr.metrics.niqe import calculate_niqe
                self.calculate_niqe = calculate_niqe
                self.backend = "basicsr"
                print("NIQE 使用 backend: basicsr")
                return
            except Exception as e:
                if backend == "basicsr":
                    raise RuntimeError(f"basicsr NIQE 載入失敗: {e}")
                print(f"[Warning] basicsr NIQE 不可用，改試其他 backend: {e}")

        if backend in ["auto", "pyiqa"]:
            import pyiqa
            self.metric = pyiqa.create_metric("niqe", device=device)
            self.metric.eval()
            self.backend = "pyiqa"
            print("NIQE 使用 backend: pyiqa")
            return

        raise ValueError(f"未知 niqe_backend: {backend}")

    def _load_npz_params(self, npz_path):
        data = np.load(npz_path)
        keys = set(data.files)
        mu_key = "mu_pris_param" if "mu_pris_param" in keys else ("mu_prisparam" if "mu_prisparam" in keys else None)
        cov_key = "cov_pris_param" if "cov_pris_param" in keys else ("cov_prisparam" if "cov_prisparam" in keys else None)
        if mu_key is None or cov_key is None:
            raise KeyError(f"NIQE npz 缺少 mu/cov 參數，實際 keys={data.files}")
        self.mu_pris_param = np.asarray(data[mu_key]).reshape(-1)
        self.cov_pris_param = np.asarray(data[cov_key])

    @staticmethod
    def _estimate_aggd_param(block):
        from scipy.special import gamma
        block = block.astype(np.float64).ravel()
        gam = np.arange(0.2, 10.001, 0.001)
        r_gam = (gamma(2.0 / gam) ** 2) / (gamma(1.0 / gam) * gamma(3.0 / gam))
        left = block[block < 0]
        right = block[block > 0]
        left_std = np.sqrt(np.mean(left ** 2)) if left.size else 0.0
        right_std = np.sqrt(np.mean(right ** 2)) if right.size else 0.0
        gammahat = left_std / (right_std + 1e-12)
        rhat = (np.mean(np.abs(block)) ** 2) / (np.mean(block ** 2) + 1e-12)
        rhatnorm = rhat * (((gammahat ** 3) + 1) * (gammahat + 1)) / ((((gammahat ** 2) + 1) ** 2) + 1e-12)
        alpha = gam[np.argmin((r_gam - rhatnorm) ** 2)]
        beta_l = left_std * np.sqrt(gamma(1.0 / alpha) / gamma(3.0 / alpha))
        beta_r = right_std * np.sqrt(gamma(1.0 / alpha) / gamma(3.0 / alpha))
        return alpha, beta_l, beta_r

    @staticmethod
    def _rgb_to_y(img):
        img = img.astype(np.float64)
        if img.ndim == 2:
            return img
        return 16.0 + (65.481 * img[:, :, 0] + 128.553 * img[:, :, 1] + 24.966 * img[:, :, 2]) / 255.0

    @staticmethod
    def _imresize_half(img):
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        new_size = (max(1, pil.size[0] // 2), max(1, pil.size[1] // 2))
        pil = pil.resize(new_size, Image.BICUBIC)
        return np.asarray(pil).astype(np.float64)

    @classmethod
    def _compute_feature(cls, block):
        from scipy.ndimage import convolve
        from scipy.special import gamma
        block = block.astype(np.float64)
        kernel = np.array([
            [0.0000,0.0000,0.0003,0.0011,0.0022,0.0027,0.0022,0.0011,0.0003,0.0000,0.0000],
            [0.0000,0.0010,0.0050,0.0137,0.0253,0.0307,0.0253,0.0137,0.0050,0.0010,0.0000],
            [0.0003,0.0050,0.0240,0.0651,0.1206,0.1465,0.1206,0.0651,0.0240,0.0050,0.0003],
            [0.0011,0.0137,0.0651,0.1769,0.3275,0.3979,0.3275,0.1769,0.0651,0.0137,0.0011],
            [0.0022,0.0253,0.1206,0.3275,0.6065,0.7365,0.6065,0.3275,0.1206,0.0253,0.0022],
            [0.0027,0.0307,0.1465,0.3979,0.7365,0.8940,0.7365,0.3979,0.1465,0.0307,0.0027],
            [0.0022,0.0253,0.1206,0.3275,0.6065,0.7365,0.6065,0.3275,0.1206,0.0253,0.0022],
            [0.0011,0.0137,0.0651,0.1769,0.3275,0.3979,0.3275,0.1769,0.0651,0.0137,0.0011],
            [0.0003,0.0050,0.0240,0.0651,0.1206,0.1465,0.1206,0.0651,0.0240,0.0050,0.0003],
            [0.0000,0.0010,0.0050,0.0137,0.0253,0.0307,0.0253,0.0137,0.0050,0.0010,0.0000],
            [0.0000,0.0000,0.0003,0.0011,0.0022,0.0027,0.0022,0.0011,0.0003,0.0000,0.0000],
        ], dtype=np.float64)
        kernel = kernel / kernel.sum()
        mu = convolve(block, kernel, mode="nearest")
        sigma = np.sqrt(np.abs(convolve(block * block, kernel, mode="nearest") - mu * mu))
        mscn = (block - mu) / (sigma + 1.0)
        alpha, beta_l, beta_r = cls._estimate_aggd_param(mscn)
        feat = [alpha, (beta_l + beta_r) / 2]
        for shift in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            shifted = np.roll(mscn, shift, axis=(0, 1))
            pair = mscn * shifted
            alpha, beta_l, beta_r = cls._estimate_aggd_param(pair)
            mean = (beta_r - beta_l) * (gamma(2.0 / alpha) / gamma(1.0 / alpha))
            feat.extend([alpha, mean, beta_l, beta_r])
        return np.array(feat, dtype=np.float64)

    @classmethod
    def _niqe_npz_score(cls, img_rgb_uint8, mu_pris_param, cov_pris_param, block_size=96):
        img = cls._rgb_to_y(img_rgb_uint8)
        feats_all = []
        for _scale in [1, 2]:
            h, w = img.shape[:2]
            h_c = (h // block_size) * block_size
            w_c = (w // block_size) * block_size
            if h_c < block_size or w_c < block_size:
                break
            img_c = img[:h_c, :w_c]
            feats = []
            for i in range(0, h_c, block_size):
                for j in range(0, w_c, block_size):
                    feats.append(cls._compute_feature(img_c[i:i + block_size, j:j + block_size]))
            feats_all.append(np.vstack(feats))
            img = cls._imresize_half(img)
        if len(feats_all) == 0:
            return np.nan

        # Official NIQE-like implementations concatenate multi-scale features.
        # For arbitrary image sizes, the number of blocks at scale 1 and scale 2
        # can differ, e.g. 25 vs 4 for 512x512 with 96x96 blocks. Align rows
        # before hstack to avoid a shape mismatch.
        row_counts = [f.shape[0] for f in feats_all]
        if len(set(row_counts)) == 1:
            features = np.hstack(feats_all)
        else:
            min_rows = min(row_counts)
            if min_rows <= 0:
                return np.nan
            features = np.hstack([f[:min_rows] for f in feats_all])

        mu_distparam = np.nanmean(features, axis=0)
        cov_distparam = np.cov(features, rowvar=False)
        if cov_distparam.ndim == 0:
            cov_distparam = np.eye(mu_distparam.size) * float(cov_distparam)

        # If the provided NIQE npz uses a different feature dimension, skip rather
        # than crashing the whole evaluation.
        if mu_pris_param.shape[0] != mu_distparam.shape[0] or cov_pris_param.shape[0] != mu_distparam.shape[0]:
            return np.nan

        invcov = np.linalg.pinv((cov_pris_param + cov_distparam) / 2.0)
        diff = mu_pris_param - mu_distparam
        return float(np.sqrt(np.abs(diff @ invcov @ diff.T)))

    @torch.no_grad()
    def score_one(self, img_tensor):
        if self.backend == "pyiqa":
            return self.metric(img_tensor).mean().item()
        img = img_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        img = (img * 255.0).round().clip(0, 255).astype("uint8")
        if self.backend == "basicsr":
            return float(self.calculate_niqe(img, crop_border=0, input_order="HWC", convert_to="y"))
        if self.backend == "npz":
            return self._niqe_npz_score(img, self.mu_pris_param, self.cov_pris_param)
        return np.nan


class NIQEMetric:
    def __init__(self, device: str, skip: bool, backend: str, npz_path: str):
        self.enabled = False
        self.scores: List[float] = []
        if skip:
            return
        try:
            self.metric = NIQEMetricWrapper(device=device, backend=backend, npz_path=npz_path if npz_path else None)
            self.enabled = True
        except Exception as e:
            print(f"[Warning] NIQE 載入失敗，已跳過: {e}")

    @torch.no_grad()
    def update(self, pred: torch.Tensor):
        if not self.enabled:
            return
        for i in range(pred.shape[0]):
            try:
                s = self.metric.score_one(pred[i:i+1])
                if np.isfinite(s):
                    self.scores.append(float(s))
            except Exception as e:
                print(f"[Warning] NIQE failed on one image, skipped: {e}")

    def compute(self) -> Dict[str, float]:
        return {"NIQE": safe_mean(self.scores) if self.enabled else -1.0}


class FSIMMetric:
    def __init__(self, skip: bool):
        self.enabled = False
        self.scores: List[float] = []
        if skip:
            return
        try:
            from piq import fsim
            self.fsim = fsim
            self.enabled = True
            print("FSIM 使用 backend: piq")
        except Exception as e:
            print(f"[Warning] 找不到 piq，FSIM 會跳過。安裝方式: pip install piq。原因: {e}")

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        try:
            self.scores.append(float(self.fsim(pred, gt, data_range=1.0).item()))
        except Exception as e:
            print(f"[Warning] FSIM failed on one batch, skipped: {e}")

    def compute(self) -> Dict[str, float]:
        return {"FSIM": safe_mean(self.scores) if self.enabled else -1.0}


class ArcFaceIdentityMetric:
    """InsightFace ArcFace cosine similarity + face detection rate."""
    def __init__(self, device: str, model_name: str, model_root: str, det_size: int, det_thresh: float, skip: bool):
        self.enabled = False
        self.device = device
        self.scores: List[float] = []
        self.per_image: Dict[str, float] = {}
        self.n = 0
        self.pred_detected = 0
        self.gt_detected = 0
        self.pair_success = 0
        if skip:
            return
        try:
            import cv2
            from insightface.app import FaceAnalysis
            self.cv2 = cv2
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
            kwargs = {"name": model_name, "providers": providers}
            if model_root:
                kwargs["root"] = model_root
            self.app = FaceAnalysis(**kwargs)
            self.app.prepare(
                ctx_id=0 if device == "cuda" else -1,
                det_thresh=det_thresh,
                det_size=(det_size, det_size),
            )
            self.enabled = True
            print(f"ArcFace 載入完成: {model_name}")
        except Exception as e:
            print(f"[Warning] ArcFace 載入失敗，已跳過: {e}")

    @staticmethod
    def _largest_face(faces):
        if not faces:
            return None
        return max(faces, key=lambda f: max(0, f.bbox[2] - f.bbox[0]) * max(0, f.bbox[3] - f.bbox[1]))

    def _embedding_from_path(self, img_path: str):
        img_bgr = self.cv2.imread(img_path)

        if img_bgr is None:
            return None

        faces = self.app.get(img_bgr)
        face = self._largest_face(faces)

        if face is None or not hasattr(face, "embedding"):
            return None

        emb = np.asarray(face.embedding, dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-12)

    @torch.no_grad()
    def update(self, pred_paths: List[str], gt_paths: List[str]):
        if not self.enabled:
            return

        for p_path, g_path in zip(pred_paths, gt_paths):
            self.n += 1

            p_emb = self._embedding_from_path(p_path)
            g_emb = self._embedding_from_path(g_path)

            if p_emb is not None:
                self.pred_detected += 1

            if g_emb is not None:
                self.gt_detected += 1

            if p_emb is not None and g_emb is not None:
                sim = float(np.dot(p_emb, g_emb))
                self.scores.append(sim)
                self.per_image[p_path] = sim
                self.pair_success += 1
            else:
                self.per_image[p_path] = np.nan

    def compute(self) -> Dict[str, float]:
        if not self.enabled or self.n == 0:
            return {
                "ARCFACE_SIM": -1.0,
                "PRED_FACE_DET_RATE": -1.0,
                "GT_FACE_DET_RATE": -1.0,
                "ARCFACE_PAIR_SUCCESS_RATE": -1.0,
            }
        return {
            "ARCFACE_SIM": safe_mean(self.scores),
            "PRED_FACE_DET_RATE": self.pred_detected / self.n,
            "GT_FACE_DET_RATE": self.gt_detected / self.n,
            "ARCFACE_PAIR_SUCCESS_RATE": self.pair_success / self.n,
        }


class LandmarkMetric:
    def __init__(self, task_path: str, skip: bool):
        self.enabled = False
        self.distances: List[float] = []
        self.n = 0
        self.pred_detected = 0
        self.gt_detected = 0
        self.pair_success = 0
        if skip:
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            if not os.path.isfile(task_path):
                raise FileNotFoundError(f"找不到 landmarker task: {task_path}")
            self.mp = mp
            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)
            self.enabled = True
            print(f"MediaPipe FaceLandmarker 載入完成: {task_path}")
        except Exception as e:
            print(f"[Warning] Landmark 載入失敗，已跳過: {e}")

    def _extract(self, img_uint8: np.ndarray):
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=img_uint8)
        result = self.detector.detect(mp_image)
        if not result.face_landmarks:
            return None
        h, w, _ = img_uint8.shape
        pts = [[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]]
        return torch.tensor(pts, dtype=torch.float32)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        pred_np = (pred.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype("uint8")
        gt_np = (gt.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype("uint8")
        for p_img, g_img in zip(pred_np, gt_np):
            self.n += 1
            p_pts = self._extract(p_img)
            g_pts = self._extract(g_img)
            if p_pts is not None:
                self.pred_detected += 1
            if g_pts is not None:
                self.gt_detected += 1
            if p_pts is None or g_pts is None:
                continue
            self.pair_success += 1
            g_min = g_pts.min(dim=0).values
            g_max = g_pts.max(dim=0).values
            diag = torch.norm(g_max - g_min, p=2).item()
            if diag > 1e-6:
                self.distances.append(torch.norm(p_pts - g_pts, dim=1).mean().item() / diag)

    def compute(self) -> Dict[str, float]:
        if not self.enabled or self.n == 0:
            return {"LANDMARK_L1": -1.0, "LANDMARK_SIM": -1.0, "MP_FACE_DET_RATE": -1.0, "LANDMARK_PAIR_SUCCESS_RATE": -1.0}
        dist = safe_mean(self.distances)
        return {
            "LANDMARK_L1": dist,
            "LANDMARK_SIM": max(0.0, 1.0 - dist) if dist >= 0 else -1.0,
            "MP_FACE_DET_RATE": self.pred_detected / self.n,
            "LANDMARK_PAIR_SUCCESS_RATE": self.pair_success / self.n,
        }

    def close(self):
        if self.enabled:
            self.detector.close()


class FaceRealFakeClassifierMetric:
    """Use your MicroViT fake/real classifier to judge generated images.

    Assumption: classifier positive index = fake.
    pass_as_real_rate = proportion of generated images with fake_prob < threshold.
    """
    def __init__(
        self,
        device: str,
        model_name: str,
        weights: str,
        fake_idx: int,
        threshold: float,
        img_size: int,
        skip: bool,
    ):
        self.enabled = False
        self.device = device
        self.fake_idx = fake_idx
        self.threshold = threshold
        self.fake_probs: List[float] = []
        self.per_image: Dict[str, float] = {}
        if skip or not weights:
            return
        try:
            import timm
            sys.path.append(".")
            try:
                import models.build  # noqa: F401
            except Exception:
                pass
            self.model = timm.create_model(model_name, pretrained=False, num_classes=2).to(device)
            ckpt = torch.load(weights, map_location=device, weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                sd = ckpt["state_dict"]
            elif isinstance(ckpt, dict) and "model" in ckpt:
                sd = ckpt["model"]
            else:
                sd = ckpt
            sd = {k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            print(f"Fake/Real classifier 載入完成: {weights}")
            print(f"  Missing keys={len(missing)}, Unexpected keys={len(unexpected)}")
            self.model.eval()
            self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            self.img_size = img_size
            self.enabled = True
        except Exception as e:
            print(f"[Warning] Fake/Real classifier 載入失敗，已跳過: {e}")

    @torch.no_grad()
    def update(self, pred: torch.Tensor, pred_paths: List[str]):
        if not self.enabled:
            return
        x = F.interpolate(pred, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = self.norm(x)
        logits = self.model(x.to(self.device))
        probs = torch.softmax(logits, dim=1)[:, self.fake_idx]
        vals = probs.detach().float().cpu().tolist()
        self.fake_probs.extend(vals)
        for path, val in zip(pred_paths, vals):
            self.per_image[path] = float(val)

    def compute(self) -> Dict[str, float]:
        if not self.enabled or not self.fake_probs:
            return {"FAKE_PROB_MEAN": -1.0, "PRED_FAKE_RATE": -1.0, "PASS_AS_REAL_RATE": -1.0}
        arr = np.asarray(self.fake_probs, dtype=np.float32)
        return {
            "FAKE_PROB_MEAN": float(arr.mean()),
            "PRED_FAKE_RATE": float((arr >= self.threshold).mean()),
            "PASS_AS_REAL_RATE": float((arr < self.threshold).mean()),
        }


class DeepFaceAttributeMetric:
    """Age/gender/emotion preservation using DeepFace. Optional and relatively slow."""
    def __init__(self, enable: bool, detector_backend: str):
        self.enabled = False
        self.age_mae: List[float] = []
        self.gender_match: List[float] = []
        self.emotion_match: List[float] = []
        self.failed = 0
        self.n = 0
        if not enable:
            return
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            self.detector_backend = detector_backend
            self.enabled = True
            print(f"DeepFace attribute metric 載入完成，backend={detector_backend}")
        except Exception as e:
            print(f"[Warning] DeepFace attribute 載入失敗，已跳過: {e}")

    @staticmethod
    def _parse_gender(res):
        if "dominant_gender" in res:
            return str(res["dominant_gender"]).lower()
        g = res.get("gender", None)
        if isinstance(g, dict) and g:
            return max(g.items(), key=lambda kv: kv[1])[0].lower()
        if isinstance(g, str):
            return g.lower()
        return None

    @staticmethod
    def _parse_emotion(res):
        if "dominant_emotion" in res:
            return str(res["dominant_emotion"]).lower()
        e = res.get("emotion", None)
        if isinstance(e, dict) and e:
            return max(e.items(), key=lambda kv: kv[1])[0].lower()
        return None

    def _analyze(self, img_rgb_uint8: np.ndarray):
        try:
            # DeepFace accepts numpy RGB/BGR inconsistently by version; this still works in most recent versions.
            out = self.DeepFace.analyze(
                img_path=img_rgb_uint8,
                actions=["age", "gender", "emotion"],
                detector_backend=self.detector_backend,
                enforce_detection=False,
                silent=True,
            )
            if isinstance(out, list):
                out = out[0]
            return out
        except Exception:
            return None

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if not self.enabled:
            return
        pred_np = (pred.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype("uint8")
        gt_np = (gt.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype("uint8")
        for p_img, g_img in zip(pred_np, gt_np):
            self.n += 1
            p = self._analyze(p_img)
            g = self._analyze(g_img)
            if p is None or g is None:
                self.failed += 1
                continue
            try:
                self.age_mae.append(abs(float(p.get("age", np.nan)) - float(g.get("age", np.nan))))
            except Exception:
                pass
            pg, gg = self._parse_gender(p), self._parse_gender(g)
            if pg is not None and gg is not None:
                self.gender_match.append(1.0 if pg == gg else 0.0)
            pe, ge = self._parse_emotion(p), self._parse_emotion(g)
            if pe is not None and ge is not None:
                self.emotion_match.append(1.0 if pe == ge else 0.0)

    def compute(self) -> Dict[str, float]:
        if not self.enabled:
            return {"ATTR_AGE_MAE": -1.0, "ATTR_GENDER_MATCH": -1.0, "ATTR_EMOTION_MATCH": -1.0, "ATTR_SUCCESS_RATE": -1.0}
        success = (self.n - self.failed) / self.n if self.n else -1.0
        return {
            "ATTR_AGE_MAE": safe_mean(self.age_mae),
            "ATTR_GENDER_MATCH": safe_mean(self.gender_match),
            "ATTR_EMOTION_MATCH": safe_mean(self.emotion_match),
            "ATTR_SUCCESS_RATE": success,
        }


def parse_args():
    p = argparse.ArgumentParser(description="Face de-identification SOTA-style metrics")
    p.add_argument("--gt_path", required=True, type=str, help="source/GT 圖片資料夾")
    p.add_argument("--pred_path", required=True, type=str, help="generated/pred 圖片資料夾")
    p.add_argument("--save_csv", default="face_sota_metrics.csv", type=str)
    p.add_argument("--detail_csv", default="", type=str, help="逐張圖片結果 CSV，空白表示不輸出")
    p.add_argument("--exp_name", default="Face_DeID_Eval", type=str)
    p.add_argument("--batch_size", default=8, type=int)
    p.add_argument("--img_size", default=512, type=int)
    p.add_argument("--max_pairs", default=0, type=int)
    p.add_argument("--match_mode", default="auto", choices=["auto", "exact", "prefix", "sorted"])
    p.add_argument("--prefix_regex", default=r"^([0-9]+)")
    p.add_argument("--include_all_preds", action="store_true")

    # Basic skips
    p.add_argument("--skip_clip", action="store_true")
    p.add_argument("--skip_dist", action="store_true", help="跳過 FID/KID/IS")
    p.add_argument("--skip_fsim", action="store_true", help="跳過 FSIM")
    p.add_argument("--skip_niqe", action="store_true", help="跳過 NIQE")
    p.add_argument("--skip_arcface", action="store_true")
    p.add_argument("--skip_landmark", action="store_true")

    # CLIP
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch32", type=str)
    p.add_argument("--clip_local_only", action="store_true")

    # NIQE
    p.add_argument("--niqe_backend", default="auto", choices=["auto", "basicsr", "pyiqa", "npz"], type=str)
    p.add_argument("--niqe_npz_path", default="", type=str)

    # Identity model selector: keep original argument name. Example: --id_models arcface
    p.add_argument("--id_models", default="", type=str, help="逗號分隔，例如 arcface。空白表示不算 identity model。")

    # ArcFace / InsightFace
    p.add_argument("--arcface_model_name", default="buffalo_l", type=str)
    p.add_argument("--arcface_model_root", default="", type=str)
    p.add_argument("--arcface_det_size", default=640, type=int)
    p.add_argument("--arcface_det_thresh", default=0.1, type=float, help="InsightFace detector 閾值；sanity check 建議先用 0.1")

    # MediaPipe landmark
    p.add_argument("--landmarker_task", default="./face_landmarker.task", type=str)

    # Fake/Real classifier
    p.add_argument("--face_classifier_weights", default="", type=str, help="真假臉分類器權重；空白表示跳過")
    p.add_argument("--face_classifier_model", default="microvit_1", type=str)
    p.add_argument("--face_classifier_img_size", default=224, type=int)
    p.add_argument("--face_classifier_fake_idx", default=0, type=int, help="fake 類別 index，ImageFolder 通常 fake=0, real=1")
    p.add_argument("--face_classifier_thr", default=0.4, type=float, help="fake 判定閾值，例如你目前選 0.4")

    # Attribute preservation
    p.add_argument("--enable_attr", action="store_true", help="啟用 DeepFace age/gender/emotion preservation，較慢且需權重可用")
    p.add_argument("--attr_detector_backend", default="opencv", type=str)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用裝置: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset = PairedFaceDataset(
        gt_root=args.gt_path,
        pred_root=args.pred_path,
        img_size=args.img_size,
        match_mode=args.match_mode,
        prefix_regex=args.prefix_regex,
        include_all_preds=args.include_all_preds,
        max_pairs=args.max_pairs,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))

    id_models = parse_id_models(args.id_models)
    full_ref = FullReferenceMetrics(device)
    dist_metrics = DistributionMetrics(device, len(dataset), args.skip_dist)
    fsim_metric = FSIMMetric(args.skip_fsim)
    niqe_metric = NIQEMetric(device, args.skip_niqe, args.niqe_backend, args.niqe_npz_path)
    clip_metric = ClipSimilarityMetric(device, args.clip_model, args.clip_local_only, args.skip_clip)
    arcface_skip = args.skip_arcface or ("arcface" not in id_models)
    arcface = ArcFaceIdentityMetric(
        device,
        args.arcface_model_name,
        args.arcface_model_root,
        args.arcface_det_size,
        args.arcface_det_thresh,
        arcface_skip,
    )
    landmark = LandmarkMetric(args.landmarker_task, args.skip_landmark)
    face_cls = FaceRealFakeClassifierMetric(
        device=device,
        model_name=args.face_classifier_model,
        weights=args.face_classifier_weights,
        fake_idx=args.face_classifier_fake_idx,
        threshold=args.face_classifier_thr,
        img_size=args.face_classifier_img_size,
        skip=(args.face_classifier_weights == ""),
    )
    attr = DeepFaceAttributeMetric(args.enable_attr, args.attr_detector_backend)

    detail_rows = []
    print("開始計算 face de-identification metrics...")
    for batch_gt, batch_pred, gt_paths, pred_paths in tqdm(loader):
        batch_gt = batch_gt.to(device, non_blocking=True)
        batch_pred = batch_pred.to(device, non_blocking=True)

        full_ref.update(batch_pred, batch_gt)
        dist_metrics.update(batch_pred, batch_gt)
        fsim_metric.update(batch_pred, batch_gt)
        niqe_metric.update(batch_pred)
        clip_metric.update(batch_pred, batch_gt)
        arcface.update(list(pred_paths), list(gt_paths))
        landmark.update(batch_pred, batch_gt)
        face_cls.update(batch_pred, list(pred_paths))
        attr.update(batch_pred, batch_gt)

        if args.detail_csv:
            for g, pth in zip(gt_paths, pred_paths):
                detail_rows.append({
                    "gt_path": g,
                    "pred_path": pth,
                })

    try:
        results: Dict[str, float] = {}
        results.update(full_ref.compute())
        results.update(dist_metrics.compute())
        results.update(fsim_metric.compute())
        results.update(niqe_metric.compute())
        results.update(clip_metric.compute())
        results.update(arcface.compute())
        results.update(landmark.compute())
        results.update(face_cls.compute())
        results.update(attr.compute())
    finally:
        landmark.close()

    print("\n" + "=" * 72)
    print("【Face De-identification / Anonymization Evaluation】")
    print("=" * 72)
    print(f"Exp_Name   : {args.exp_name}")
    print(f"Pairs      : {len(dataset)}")
    print(f"GT/source  : {args.gt_path}")
    print(f"Generated  : {args.pred_path}")

    # ============================================================
    # Main table: recommended SOTA comparison metrics
    # ============================================================
    print("-" * 72)
    print("【主要指標 / Main SOTA Metrics】")
    print("-" * 72)
    print("Identity / Privacy")
    print_metric(results, "ARCFACE_SIM", "↓ 越低越去識別化")
    print_metric(results, "MP_FACE_DET_RATE", "↑ 生成臉可偵測率")

    print("\nStructure / Usability")
    print_metric(results, "LANDMARK_L1", "↓ 姿態/幾何差異")

    print("\nImage Quality / Distribution")
    print_metric(results, "FID", "↓ 生成分布距離")
    print_metric(results, "KID", "↓ 生成分布距離")
    print_metric(results, "LPIPS", "適中；太低可能過像 source，太高可能失真")
    print_metric(results, "CLIP_SIM", "↑ 語意/視覺相似")

    print("\nFake/Real Classifier")
    print_metric(results, "PASS_AS_REAL_RATE", "↑ 通過真假臉分類器比例")
    print_metric(results, "FAKE_PROB_MEAN", "↓ 越不像 fake 越好")

    # ============================================================
    # Secondary table: supplementary metrics, only print available values.
    # N/A metrics such as disabled attributes will not be printed.
    # ============================================================
    print("-" * 72)
    print("【次要 / 補充指標】")
    print("-" * 72)
    print("Identity / Detection Diagnostics")
    print_metric(results, "PRED_FACE_DET_RATE", "ArcFace 生成臉偵測率")
    print_metric(results, "ARCFACE_PAIR_SUCCESS_RATE", "ArcFace 配對成功率")
    print_metric(results, "GT_FACE_DET_RATE", "ArcFace source 臉偵測率")

    print("\nStructure / Attribute Preservation")
    print_metric(results, "LANDMARK_SIM", "↑ 粗略 landmark similarity")
    print_metric(results, "LANDMARK_PAIR_SUCCESS_RATE", "landmark 配對成功率")
    print_metric(results, "ATTR_AGE_MAE", "↓ 年齡保留誤差")
    print_metric(results, "ATTR_GENDER_MATCH", "↑ 性別保留率")
    print_metric(results, "ATTR_EMOTION_MATCH", "↑ 表情保留率")
    print_metric(results, "ATTR_SUCCESS_RATE", "attribute 計算成功率")

    print("\nImage Quality / Reference Similarity")
    print_metric(results, "SSIM", "↑ 結構相似")
    print_metric(results, "PSNR", "↑ 像素重建相似")
    print_metric(results, "FSIM", "↑ 特徵相似")
    print_metric(results, "NIQE", "↓ 無參考影像品質")
    if metric_valid(results.get("IS_MEAN", -1.0)):
        print(f"{'IS_MEAN':<27}: {fmt(results['IS_MEAN'])} ± {fmt(results.get('IS_STD', -1.0))}  ↑ Inception Score")

    print("\nFake/Real Classifier Diagnostics")
    print_metric(results, "PRED_FAKE_RATE", "↓ 被判 fake 的比例")
    print("=" * 72)

    # CSV 欄位也分成主要與次要。
    # 若 attribute 指標沒有啟用而為 N/A，會自動不寫入 CSV，避免表格出現一排無意義 N/A。
    base_header = [
        "Timestamp", "Exp_Name", "Pairs", "GT_Path", "Pred_Path", "Match_Mode",
    ]
    main_header = [
        "ARCFACE_SIM", "MP_FACE_DET_RATE", "LANDMARK_L1",
        "FID", "KID", "LPIPS", "CLIP_SIM",
        "PASS_AS_REAL_RATE", "FAKE_PROB_MEAN",
    ]
    secondary_header = [
        "PRED_FACE_DET_RATE", "ARCFACE_PAIR_SUCCESS_RATE", "GT_FACE_DET_RATE",
        "LANDMARK_SIM", "LANDMARK_PAIR_SUCCESS_RATE",
        "SSIM", "PSNR", "FSIM", "NIQE", "IS_MEAN", "IS_STD",
        "PRED_FAKE_RATE", "FACE_CLS_THR",
    ]
    optional_attr_header = [
        "ATTR_AGE_MAE", "ATTR_GENDER_MATCH", "ATTR_EMOTION_MATCH", "ATTR_SUCCESS_RATE",
    ]
    attr_header = [k for k in optional_attr_header if metric_valid(results.get(k, -1.0))]
    header = base_header + main_header + secondary_header + attr_header

    row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Exp_Name": args.exp_name,
        "Pairs": len(dataset),
        "GT_Path": args.gt_path,
        "Pred_Path": args.pred_path,
        "Match_Mode": args.match_mode,
        "FACE_CLS_THR": args.face_classifier_thr,
    }
    row.update(results)

    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    write_header = True
    append_mode = "a"
    if os.path.isfile(args.save_csv):
        try:
            with open(args.save_csv, "r", encoding="utf-8") as f:
                old_header = f.readline().strip().split(",")
            if old_header == header:
                write_header = False
            else:
                # 欄位變動時避免新舊 header 混在一起，改寫入同目錄的新檔。
                root, ext = os.path.splitext(args.save_csv)
                args.save_csv = f"{root}_clean{ext or '.csv'}"
                write_header = not os.path.isfile(args.save_csv)
        except Exception:
            write_header = True

    with open(args.save_csv, append_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in header})
    print(f"摘要結果已寫入: {args.save_csv}")

    if args.detail_csv:
        for r in detail_rows:
            p = r["pred_path"]
            if arcface.enabled:
                r["arcface_sim"] = arcface.per_image.get(p, "")
            if face_cls.enabled:
                r["fake_prob"] = face_cls.per_image.get(p, "")
        os.makedirs(os.path.dirname(args.detail_csv) or ".", exist_ok=True)
        with open(args.detail_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["gt_path", "pred_path", "arcface_sim", "fake_prob"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in detail_rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"逐張結果已寫入: {args.detail_csv}")


if __name__ == "__main__":
    main()
