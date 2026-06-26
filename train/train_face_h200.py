#!/usr/bin/env python
# coding=utf-8
"""
Stable Diffusion v1.5 Face LoRA + PromptLearner + Multi-ControlNet training script.

Key changes vs. the prototype:
1. FaceMesh/Canny controls are precomputed and cached before training.
2. UNet base / VAE / ControlNets are frozen; only LoRA + PromptLearner train.
3. Clean LoRA-only checkpoint export plus PromptLearner checkpoint.
4. Resume, validation loss, logging, gradient clipping, LR scheduler, SNR weighting.
5. DataLoader tuned for high-end GPU training without doing MediaPipe in every batch.

Expected project files:
- prompt_learner.py with class PromptLearner(...)
- MediaPipe face landmarker .task model passed by --face_landmarker_model_path
"""

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
try:
    from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel
except Exception:
    from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel
from einops import rearrange, repeat
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from prompt_learner import PromptLearner

# Keep this conservative. Your original script required 0.17.0.dev0, but many servers use newer diffusers.
check_min_version("0.17.0")
logger = get_logger(__name__, log_level="INFO")

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ============================================================
# Argument parsing
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Production-oriented H200/H100/A100 training script: Face LoRA + PromptLearner + Multi-ControlNet"
    )

    # Paths
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--face_landmarker_model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output_face_lora_controlnet")
    parser.add_argument("--control_cache_dir", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint-xxxx/train_state.pt or 'latest'.")

    # ControlNet checkpoints
    parser.add_argument("--controlnet_face_name_or_path", type=str, default="CrucibleAI/ControlNetMediaPipeFace")
    parser.add_argument("--controlnet_face_subfolder", type=str, default="diffusion_sd15")
    parser.add_argument("--controlnet_canny_name_or_path", type=str, default="lllyasviel/sd-controlnet-canny")
    parser.add_argument("--controlnet_canny_subfolder", type=str, default=None)
    parser.add_argument("--face_control_scale", type=float, default=0.80)
    parser.add_argument("--canny_control_scale", type=float, default=0.50)

    # Data / preprocessing
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--center_crop", action="store_true", default=True)
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--force_recompute_controls", action="store_true")
    parser.add_argument("--face_draw_mode", type=str, default="contours", choices=["contours", "tesselation", "points"])
    parser.add_argument("--face_line_thickness", type=int, default=1)
    parser.add_argument("--face_point_radius", type=int, default=1)
    parser.add_argument("--canny_low", type=int, default=100)
    parser.add_argument("--canny_high", type=int, default=200)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--validation_split", type=float, default=0.02, help="0 disables validation split.")
    parser.add_argument("--max_validation_batches", type=int, default=8)

    # Train settings. Defaults are safe for the 48GB VRAM shown in your nvidia-smi.
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="PromptLearner learning rate.")
    parser.add_argument("--lora_learning_rate", type=float, default=1e-5)
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"])
    parser.add_argument("--lr_warmup_steps", type=int, default=200)
    parser.add_argument("--scale_lr", action="store_true", help="Scale LR by batch size * grad accumulation * num processes.")
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--snr_gamma", type=float, default=5.0, help="Set 0 to disable min-SNR loss weighting.")

    # LoRA / PromptLearner
    parser.add_argument("--class_prompt", type=str, default="person face", help="Single class name for PromptLearner. Avoid ImageNet classes for face data.")
    parser.add_argument("--n_ctx", type=int, default=4)
    parser.add_argument("--n_prompts", type=int, default=32)
    parser.add_argument("--reparam_samples", type=int, default=2)
    parser.add_argument("--ortho_loss_weight", type=float, default=0.001)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", type=str, default="to_q,to_k,to_v,to_out.0")

    # Performance
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_cpu", action="store_true", help="Allow running without CUDA. Not recommended except for debugging/precomputing controls.")
    parser.add_argument("--allow_tf32", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # Logging / checkpointing
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=5)
    parser.add_argument("--tracker_project_name", type=str, default="face_lora_prompt_multicontrol")

    args = parser.parse_args()

    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank
    if args.control_cache_dir is None:
        args.control_cache_dir = os.path.join(args.output_dir, "control_cache")
    if args.snr_gamma is not None and args.snr_gamma <= 0:
        args.snr_gamma = None
    if args.validation_split < 0 or args.validation_split >= 0.5:
        raise ValueError("--validation_split must be in [0, 0.5).")

    return args


# ============================================================
# Utility
# ============================================================
def list_image_files(root: str) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"train_data_dir not found: {root}")
    files = [p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS]
    files = sorted(files)
    if not files:
        raise RuntimeError(f"No images found under: {root}")
    return files


def stable_rel_path(path: Path, root: Path) -> Path:
    try:
        rel = path.relative_to(root)
    except ValueError:
        h = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
        rel = Path(f"{h}_{path.name}")
    return rel.with_suffix(".png")


def cache_paths_for(img_path: Path, train_root: Path, cache_root: Path) -> Tuple[Path, Path]:
    rel = stable_rel_path(img_path, train_root)
    return cache_root / "face" / rel, cache_root / "canny" / rel


def pil_open_rgb(path: Path) -> Image.Image:
    # EXIF transpose prevents rotated training images.
    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


def safe_json_dump(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def cleanup_old_checkpoints(output_dir: str, total_limit: int) -> None:
    if total_limit is None or total_limit <= 0:
        return
    root = Path(output_dir)
    checkpoints = []
    for p in root.glob("checkpoint-*"):
        if p.is_dir():
            try:
                step = int(p.name.split("-")[-1])
                checkpoints.append((step, p))
            except ValueError:
                continue
    checkpoints.sort(key=lambda x: x[0])
    while len(checkpoints) > total_limit:
        _, old = checkpoints.pop(0)
        shutil.rmtree(old, ignore_errors=True)


def find_latest_checkpoint(output_dir: str) -> Optional[Path]:
    root = Path(output_dir)
    candidates = []
    for p in root.glob("checkpoint-*/train_state.pt"):
        try:
            step = int(p.parent.name.split("-")[-1])
            candidates.append((step, p))
        except ValueError:
            pass
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


# ============================================================
# Control image precomputation
# ============================================================
def create_face_detector(model_path: str):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    return vision.FaceLandmarker.create_from_options(options)


def get_facemesh_connections(draw_mode: str):
    """Return MediaPipe FaceMesh connections across MediaPipe versions.

    Some MediaPipe task-only installs expose mediapipe.tasks but not mp.solutions,
    which caused: AttributeError: module 'mediapipe' has no attribute 'solutions'.
    This helper avoids hard-depending on mp.solutions.
    """
    if draw_mode == "points":
        return None

    constant_name = "FACEMESH_TESSELATION" if draw_mode == "tesselation" else "FACEMESH_CONTOURS"

    # Common full MediaPipe package path.
    try:
        from mediapipe.python.solutions import face_mesh as mp_face_mesh  # type: ignore

        return getattr(mp_face_mesh, constant_name)
    except Exception:
        pass

    # Older/common public path.
    try:
        return getattr(mp.solutions.face_mesh, constant_name)  # type: ignore[attr-defined]
    except Exception:
        return None


def draw_facemesh_control(
    rgb: np.ndarray,
    detector,
    draw_mode: str = "contours",
    line_thickness: int = 1,
    point_radius: int = 1,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.face_landmarks:
        return canvas

    landmarks = result.face_landmarks[0]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    valid_pts = [(x, y) for x, y in pts if 0 <= x < w and 0 <= y < h]

    connections = get_facemesh_connections(draw_mode)

    # Fallback for MediaPipe task-only installations: draw a usable sparse mesh
    # instead of crashing. This is less ideal than contour connections but keeps
    # large FFHQ cache generation robust.
    if draw_mode == "points" or connections is None:
        for x, y in valid_pts:
            cv2.circle(canvas, (x, y), point_radius, (255, 255, 255), -1)
        if draw_mode != "points" and len(valid_pts) >= 3:
            hull = cv2.convexHull(np.asarray(valid_pts, dtype=np.int32))
            cv2.polylines(canvas, [hull], isClosed=True, color=(255, 255, 255), thickness=line_thickness, lineType=cv2.LINE_AA)
        return canvas

    for i, j in connections:
        if i < len(pts) and j < len(pts):
            x1, y1 = pts[i]
            x2, y2 = pts[j]
            if (0 <= x1 < w and 0 <= y1 < h) or (0 <= x2 < w and 0 <= y2 < h):
                cv2.line(canvas, (x1, y1), (x2, y2), (255, 255, 255), line_thickness, cv2.LINE_AA)

    return canvas


def draw_canny_control(rgb: np.ndarray, low: int, high: int) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def precompute_control_cache(args: argparse.Namespace, image_paths: Sequence[Path]) -> None:
    train_root = Path(args.train_data_dir).resolve()
    cache_root = Path(args.control_cache_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest_path = cache_root / "manifest.json"
    manifest = {
        "train_data_dir": str(train_root),
        "face_draw_mode": args.face_draw_mode,
        "face_line_thickness": args.face_line_thickness,
        "face_point_radius": args.face_point_radius,
        "canny_low": args.canny_low,
        "canny_high": args.canny_high,
        "num_images": len(image_paths),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    missing = []
    for p in image_paths:
        face_p, canny_p = cache_paths_for(p.resolve(), train_root, cache_root)
        if args.force_recompute_controls or not face_p.exists() or not canny_p.exists():
            missing.append(p)

    if not missing:
        logger.info(f"Control cache already complete: {cache_root}")
        return

    logger.info(f"Precomputing control cache: {len(missing)} / {len(image_paths)} images")
    detector = create_face_detector(args.face_landmarker_model_path)
    try:
        for p in tqdm(missing, desc="Precompute FaceMesh/Canny", dynamic_ncols=True):
            rgb = np.array(pil_open_rgb(p))
            face = draw_facemesh_control(
                rgb,
                detector,
                draw_mode=args.face_draw_mode,
                line_thickness=args.face_line_thickness,
                point_radius=args.face_point_radius,
            )
            canny = draw_canny_control(rgb, args.canny_low, args.canny_high)

            face_p, canny_p = cache_paths_for(p.resolve(), train_root, cache_root)
            face_p.parent.mkdir(parents=True, exist_ok=True)
            canny_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(face).save(face_p)
            Image.fromarray(canny).save(canny_p)
    finally:
        detector.close()

    safe_json_dump(manifest, manifest_path)


# ============================================================
# Dataset
# ============================================================
class FaceControlDataset(Dataset):
    """
    Dataset with synchronized spatial augmentation.

    Important:
    The RGB image, FaceMesh map, and Canny map must receive the same resize,
    crop, and horizontal-flip decisions. Applying RandomHorizontalFlip only to
    the RGB image misaligns structural conditions and can reduce training
    stability.
    """
    def __init__(self, image_paths: Sequence[Path], args: argparse.Namespace):
        self.image_paths = list(image_paths)
        self.train_root = Path(args.train_data_dir).resolve()
        self.cache_root = Path(args.control_cache_dir).resolve()
        self.resolution = args.resolution
        self.center_crop = args.center_crop
        self.random_flip = args.random_flip

    def __len__(self) -> int:
        return len(self.image_paths)

    def _resize(self, image: Image.Image) -> Image.Image:
        # Match torchvision Resize(int): resize the shorter edge while preserving aspect ratio.
        w, h = image.size
        if w <= h:
            new_w = self.resolution
            new_h = max(self.resolution, int(round(h * self.resolution / w)))
        else:
            new_h = self.resolution
            new_w = max(self.resolution, int(round(w * self.resolution / h)))
        return TF.resize(
            image,
            [new_h, new_w],
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )

    def _crop_params(self, image: Image.Image) -> Tuple[int, int, int, int]:
        w, h = image.size
        th = tw = self.resolution
        if self.center_crop:
            top = max(0, int(round((h - th) / 2.0)))
            left = max(0, int(round((w - tw) / 2.0)))
        else:
            top, left, th, tw = transforms.RandomCrop.get_params(image, output_size=(th, tw))
        return top, left, th, tw

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        img_path = self.image_paths[index].resolve()
        face_p, canny_p = cache_paths_for(img_path, self.train_root, self.cache_root)
        if not face_p.exists() or not canny_p.exists():
            raise FileNotFoundError(
                f"Missing control cache for {img_path}. Run the script once with valid --face_landmarker_model_path."
            )

        image = self._resize(pil_open_rgb(img_path))
        face = self._resize(pil_open_rgb(face_p))
        canny = self._resize(pil_open_rgb(canny_p))

        top, left, height, width = self._crop_params(image)
        image = TF.crop(image, top, left, height, width)
        face = TF.crop(face, top, left, height, width)
        canny = TF.crop(canny, top, left, height, width)

        if self.random_flip and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            face = TF.hflip(face)
            canny = TF.hflip(canny)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

        return {
            "pixel_values": image_tensor,
            "control_face": TF.to_tensor(face),
            "control_canny": TF.to_tensor(canny),
            "input_ids": torch.tensor(0, dtype=torch.long),
        }


def make_dataloader(dataset: Dataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    kwargs = {
        "batch_size": args.train_batch_size,
        "shuffle": shuffle,
        "num_workers": args.dataloader_num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": shuffle,
    }
    if args.dataloader_num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(dataset, **kwargs)


def split_train_val(image_paths: Sequence[Path], validation_split: float, seed: int) -> Tuple[List[Path], List[Path]]:
    paths = list(image_paths)
    rng = random_like(seed)
    rng.shuffle(paths)
    if validation_split <= 0 or len(paths) < 10:
        return paths, []
    val_n = max(1, int(len(paths) * validation_split))
    val_paths = paths[:val_n]
    train_paths = paths[val_n:]
    return train_paths, val_paths


class random_like:
    """Small wrapper to avoid importing Python random globally into worker state."""

    def __init__(self, seed: int):
        import random

        self._rng = random.Random(seed)

    def shuffle(self, x: List[Path]) -> None:
        self._rng.shuffle(x)


# ============================================================
# Loss and checkpoint helpers
# ============================================================
def compute_snr(noise_scheduler: DDPMScheduler, timesteps: torch.Tensor) -> torch.Tensor:
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device)
    sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus_alpha_prod = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alpha_prod / sqrt_one_minus_alpha_prod) ** 2
    return snr


def get_prediction_target(
    noise_scheduler: DDPMScheduler,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    prediction_type = getattr(noise_scheduler.config, "prediction_type", "epsilon")
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        return noise_scheduler.get_velocity(latents, noise, timesteps)
    raise ValueError(f"Unsupported prediction_type: {prediction_type}")


def get_prompt_learner_state_dict(prompt_learner: PromptLearner) -> Dict[str, torch.Tensor]:
    """
    Export only the compact learnable prompt tensors required for inference.
    Frozen CLIP encoder weights are reloaded from the base model and should not
    be duplicated in every checkpoint.
    """
    state = prompt_learner.state_dict()
    keep_tokens = ("ctx", "token_prefix", "token_suffix")
    return {
        k: v.detach().cpu()
        for k, v in state.items()
        if any(token in k for token in keep_tokens)
    }


def get_lora_state_dict(unet: UNet2DConditionModel) -> Dict[str, torch.Tensor]:
    try:
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(unet)
    except Exception:
        state = {k: v for k, v in unet.state_dict().items() if "lora" in k.lower()}
    return {k: v.detach().cpu() for k, v in state.items()}


def load_lora_state_dict(unet: UNet2DConditionModel, lora_state: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = unet.load_state_dict(lora_state, strict=False)
    # Missing base UNet weights are expected because we only load LoRA tensors.
    unexpected = [k for k in unexpected if "lora" not in k.lower()]
    if unexpected:
        logger.warning(f"Unexpected LoRA keys while loading: {unexpected[:10]}")


def save_checkpoint(
    accelerator: Accelerator,
    unet: UNet2DConditionModel,
    prompt_learner: PromptLearner,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    args: argparse.Namespace,
    global_step: int,
    epoch: int,
) -> None:
    if not accelerator.is_main_process:
        return

    ckpt_dir = Path(args.output_dir) / f"checkpoint-{global_step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_prompt = accelerator.unwrap_model(prompt_learner)

    train_state = {
        "global_step": global_step,
        "epoch": epoch,
        "lora": get_lora_state_dict(unwrapped_unet),
        "prompt_learner": get_prompt_learner_state_dict(unwrapped_prompt),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "args": vars(args),
    }
    torch.save(train_state, ckpt_dir / "train_state.pt")

    # Lightweight export for inference / later loading.
    torch.save(train_state["lora"], ckpt_dir / "lora_only.pt")
    torch.save(train_state["prompt_learner"], ckpt_dir / "prompt_learner.pt")
    safe_json_dump(vars(args), ckpt_dir / "training_args.json")

    cleanup_old_checkpoints(args.output_dir, args.checkpoints_total_limit)
    logger.info(f"Saved checkpoint: {ckpt_dir}")


def resolve_resume_path(args: argparse.Namespace) -> Optional[Path]:
    if args.resume_from_checkpoint is None:
        return None
    if args.resume_from_checkpoint == "latest":
        latest = find_latest_checkpoint(args.output_dir)
        if latest is None:
            logger.warning("--resume_from_checkpoint latest was set, but no checkpoint was found.")
        return latest
    p = Path(args.resume_from_checkpoint)
    if p.is_dir():
        p = p / "train_state.pt"
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


# ============================================================
# Forward step
# ============================================================
def training_forward(
    *,
    batch: Dict[str, torch.Tensor],
    vae: AutoencoderKL,
    controlnet: MultiControlNetModel,
    unet: UNet2DConditionModel,
    prompt_learner: PromptLearner,
    noise_scheduler: DDPMScheduler,
    args: argparse.Namespace,
    weight_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    pixel_values = batch["pixel_values"].to(dtype=weight_dtype)
    bsz = pixel_values.shape[0]

    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
        latents = latents * scaling_factor

    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        low=0,
        high=noise_scheduler.config.num_train_timesteps,
        size=(bsz,),
        device=latents.device,
        dtype=torch.long,
    )
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    prompt_hidden_states, ortho_loss = prompt_learner(batch["input_ids"], batch["pixel_values"])
    if prompt_hidden_states.dim() == 3:
        prompt_hidden_states = prompt_hidden_states.unsqueeze(1)
    if prompt_hidden_states.dim() != 4:
        raise RuntimeError(
            f"PromptLearner should return hidden states with shape [B, N, L, D] or [B, L, D], got {tuple(prompt_hidden_states.shape)}"
        )

    n = prompt_hidden_states.shape[1]
    if n != args.reparam_samples:
        # Do not crash; use the actual output shape. This protects you if PromptLearner internally changes N.
        logger.warning_once(f"PromptLearner returned n={n}, but --reparam_samples={args.reparam_samples}.")

    encoder_hidden_states = rearrange(prompt_hidden_states, "b n l d -> (b n) l d").to(device=noisy_latents.device, dtype=weight_dtype)
    latent_in = repeat(noisy_latents, "b c h w -> (b n) c h w", n=n)
    timestep_in = repeat(timesteps, "b -> (b n)", n=n)
    control_face = repeat(batch["control_face"].to(dtype=weight_dtype), "b c h w -> (b n) c h w", n=n)
    control_canny = repeat(batch["control_canny"].to(dtype=weight_dtype), "b c h w -> (b n) c h w", n=n)

    # ControlNets are frozen; no gradient is needed here. This saves a lot of memory and improves throughput.
    with torch.no_grad():
        down_block_res_samples, mid_block_res_sample = controlnet(
            latent_in,
            timestep_in,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=[control_face, control_canny],
            conditioning_scale=[args.face_control_scale, args.canny_control_scale],
            return_dict=False,
        )

    model_pred = unet(
        latent_in,
        timestep_in,
        encoder_hidden_states=encoder_hidden_states,
        down_block_additional_residuals=down_block_res_samples,
        mid_block_additional_residual=mid_block_res_sample,
    ).sample

    model_pred = rearrange(model_pred, "(b n) c h w -> b n c h w", b=bsz, n=n)
    target = get_prediction_target(noise_scheduler, latents, noise, timesteps)
    target = repeat(target, "b c h w -> b n c h w", n=n)

    mse = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    mse = mse.mean(dim=list(range(2, mse.ndim)))  # [B, N]

    if args.snr_gamma is not None:
        snr = compute_snr(noise_scheduler, timesteps).float()
        mse_loss_weights = torch.minimum(snr, torch.full_like(snr, args.snr_gamma)) / snr
        mse = mse * mse_loss_weights[:, None]

    denoise_loss = mse.mean()
    if not torch.is_tensor(ortho_loss):
        ortho_loss = torch.tensor(float(ortho_loss), device=denoise_loss.device)
    loss = denoise_loss + args.ortho_loss_weight * ortho_loss.float()

    logs = {
        "loss": loss.detach(),
        "denoise_loss": denoise_loss.detach(),
        "ortho_loss": ortho_loss.detach().float(),
    }
    return loss, logs


@torch.no_grad()
def run_validation(
    *,
    val_dataloader: DataLoader,
    vae: AutoencoderKL,
    controlnet: MultiControlNetModel,
    unet: UNet2DConditionModel,
    prompt_learner: PromptLearner,
    noise_scheduler: DDPMScheduler,
    accelerator: Accelerator,
    args: argparse.Namespace,
    weight_dtype: torch.dtype,
) -> Optional[float]:
    if val_dataloader is None:
        return None
    unet.eval()
    prompt_learner.eval()

    losses = []
    for i, batch in enumerate(val_dataloader):
        if i >= args.max_validation_batches:
            break
        loss, _ = training_forward(
            batch=batch,
            vae=vae,
            controlnet=controlnet,
            unet=unet,
            prompt_learner=prompt_learner,
            noise_scheduler=noise_scheduler,
            args=args,
            weight_dtype=weight_dtype,
        )
        losses.append(accelerator.gather(loss.repeat(args.train_batch_size)))

    unet.train()
    prompt_learner.train()
    if not losses:
        return None
    loss_tensor = torch.cat(losses)
    return loss_tensor.mean().item()


# ============================================================
# Main
# ============================================================
def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="tensorboard",
        project_config=ProjectConfiguration(project_dir=args.output_dir, total_limit=args.checkpoints_total_limit),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available to PyTorch, so training would run on CPU. "
            "Fix the container/GPU assignment first, or pass --allow_cpu only for debugging/control-cache precompute. "
            "Check: python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())'"
        )

    if args.seed is not None:
        set_seed(args.seed)

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # Weight dtype for frozen modules and activations.
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    else:
        weight_dtype = torch.float32

    image_paths = list_image_files(args.train_data_dir)
    if args.max_train_samples is not None:
        image_paths = image_paths[: args.max_train_samples]

    if accelerator.is_main_process:
        precompute_control_cache(args, image_paths)
    accelerator.wait_for_everyone()

    train_paths, val_paths = split_train_val(image_paths, args.validation_split, args.seed)
    train_dataset = FaceControlDataset(train_paths, args)
    val_dataset = FaceControlDataset(val_paths, args) if val_paths else None
    train_dataloader = make_dataloader(train_dataset, args, shuffle=True)
    val_dataloader = make_dataloader(val_dataset, args, shuffle=False) if val_dataset is not None else None

    logger.info(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset) if val_dataset else 0}")

    # Load frozen modules.
    controlnet_face_kwargs = {"torch_dtype": weight_dtype}
    if args.controlnet_face_subfolder:
        controlnet_face_kwargs["subfolder"] = args.controlnet_face_subfolder
    controlnet_canny_kwargs = {"torch_dtype": weight_dtype}
    if args.controlnet_canny_subfolder:
        controlnet_canny_kwargs["subfolder"] = args.controlnet_canny_subfolder

    cn_face = ControlNetModel.from_pretrained(args.controlnet_face_name_or_path, **controlnet_face_kwargs)
    cn_canny = ControlNetModel.from_pretrained(args.controlnet_canny_name_or_path, **controlnet_canny_kwargs)
    controlnet = MultiControlNetModel([cn_face, cn_canny])
    controlnet.requires_grad_(False)
    controlnet.eval()

    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae", torch_dtype=weight_dtype)
    vae.requires_grad_(False)
    vae.eval()

    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    unet.requires_grad_(False)

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    if args.enable_xformers_memory_efficient_attention:
        try:
            unet.enable_xformers_memory_efficient_attention()
            controlnet.enable_xformers_memory_efficient_attention()
        except Exception as e:
            logger.warning(f"Could not enable xformers memory efficient attention: {e}")

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    # Add LoRA to UNet.
    from peft import LoraConfig

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    unet.add_adapter(lora_config)

    # PromptLearner should use a face/person class prompt, not ImageNet classes.
    prompt_learner = PromptLearner(
        args.pretrained_model_name_or_path,
        [args.class_prompt],
        n_ctx=args.n_ctx,
        n_prompts=args.n_prompts,
        dtype=weight_dtype,
        reparam_samples=args.reparam_samples,
    )

    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        args.lora_learning_rate = args.lora_learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    
    prompt_params = [
    p for p in prompt_learner.parameters()
    if p.requires_grad
    ]
    trainable_params = [
        {"params": prompt_params, "lr": args.learning_rate},
        {"params": lora_params, "lr": args.lora_learning_rate},
    ]

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb

            optimizer_cls = bnb.optim.AdamW8bit
        except ImportError as e:
            raise ImportError("Install bitsandbytes to use --use_8bit_adam.") from e
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        trainable_params,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Resume model/optimizer/scheduler before accelerator.prepare.
    resume_path = resolve_resume_path(args)
    resume_global_step = 0
    first_epoch = 0
    if resume_path is not None:
        logger.info(f"Loading checkpoint: {resume_path}")
        state = torch.load(resume_path, map_location="cpu")
        load_lora_state_dict(unet, state["lora"])
        prompt_learner.load_state_dict(state["prompt_learner"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        resume_global_step = int(state.get("global_step", 0))
        first_epoch = int(state.get("epoch", 0))

    # Let accelerate move trainable modules and dataloaders. Frozen modules are moved manually to avoid huge checkpoint wrapping.
    unet, prompt_learner, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, prompt_learner, optimizer, train_dataloader, lr_scheduler
    )
    if val_dataloader is not None:
        val_dataloader = accelerator.prepare(val_dataloader)

    vae.to(accelerator.device, dtype=weight_dtype)
    controlnet.to(accelerator.device, dtype=weight_dtype)

    if accelerator.is_main_process:
        accelerator.init_trackers(args.tracker_project_name, config=vars(args))
        safe_json_dump(vars(args), Path(args.output_dir) / "training_args.json")

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num validation examples = {len(val_dataset) if val_dataset else 0}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  Trainable LoRA params = {sum(p.numel() for p in lora_params):,}")
    logger.info(f"  Trainable PromptLearner params = {sum(p.numel() for p in prompt_params):,}")

    global_step = resume_global_step
    progress_bar = tqdm(
        range(global_step, args.max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="Steps",
        dynamic_ncols=True,
    )

    unet.train()
    prompt_learner.train()

    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                loss, logs = training_forward(
                    batch=batch,
                    vae=vae,
                    controlnet=controlnet,
                    unet=unet,
                    prompt_learner=prompt_learner,
                    noise_scheduler=noise_scheduler,
                    args=args,
                    weight_dtype=weight_dtype,
                )

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    params_to_clip = prompt_params + [
                        p for p in unet.parameters() if p.requires_grad
                    ]
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if global_step % args.logging_steps == 0:
                    log_values = {k: v.item() if torch.is_tensor(v) else float(v) for k, v in logs.items()}
                    log_values["lr_prompt"] = lr_scheduler.get_last_lr()[0]
                    if len(lr_scheduler.get_last_lr()) > 1:
                        log_values["lr_lora"] = lr_scheduler.get_last_lr()[1]
                    accelerator.log(log_values, step=global_step)
                    progress_bar.set_postfix(loss=f"{log_values['loss']:.4f}", lr=f"{log_values['lr_prompt']:.2e}")

                if val_dataloader is not None and global_step % args.validation_steps == 0:
                    val_loss = run_validation(
                        val_dataloader=val_dataloader,
                        vae=vae,
                        controlnet=controlnet,
                        unet=unet,
                        prompt_learner=prompt_learner,
                        noise_scheduler=noise_scheduler,
                        accelerator=accelerator,
                        args=args,
                        weight_dtype=weight_dtype,
                    )
                    if val_loss is not None:
                        accelerator.log({"val_loss": val_loss}, step=global_step)
                        logger.info(f"Validation loss at step {global_step}: {val_loss:.6f}")

                if global_step % args.checkpointing_steps == 0:
                    accelerator.wait_for_everyone()
                    save_checkpoint(accelerator, unet, prompt_learner, optimizer, lr_scheduler, args, global_step, epoch)
                    accelerator.wait_for_everyone()

                if global_step >= args.max_train_steps:
                    break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    save_checkpoint(accelerator, unet, prompt_learner, optimizer, lr_scheduler, args, global_step, args.num_train_epochs)
    accelerator.end_training()


if __name__ == "__main__":
    main()
