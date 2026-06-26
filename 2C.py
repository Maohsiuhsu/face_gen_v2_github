#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
H200-friendly de-identification inference script.

Idea:
- SOURCE image provides identity to be removed and structure to preserve.
- STYLE image provides appearance / texture / color / lighting reference.
- FaceMesh + Canny are extracted from SOURCE.
- Img2Img init image uses STYLE.
- PromptLearner + LoRA + Multi-ControlNet (FaceMesh + Canny) are used together.

This makes the output more de-identified than a source-only img2img pipeline,
because the appearance prior comes from STYLE rather than SOURCE.
"""

import argparse
import gc
import os
import random
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from numpy.random import normal, seed as np_seed
from PIL import Image, ImageDraw
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
)
try:
    from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel
except Exception:
    from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel

from peft import LoraConfig
from prompt_learner import PromptLearner

try:
    from gfpgan import GFPGANer
except Exception:
    GFPGANer = None

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

FACEMESH_CONTOURS = [
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251),
    (251, 389), (389, 356), (356, 454), (454, 323), (323, 361),
    (361, 288), (288, 397), (397, 365), (365, 379), (379, 378),
    (378, 400), (400, 377), (377, 152), (152, 148), (148, 176),
    (176, 149), (149, 150), (150, 136), (136, 172), (172, 58),
    (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10),
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154),
    (154, 155), (155, 133), (33, 246), (246, 161), (161, 160), (160, 159),
    (159, 158), (158, 157), (157, 173), (173, 133),
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381),
    (381, 382), (382, 362), (263, 466), (466, 388), (388, 387), (387, 386),
    (386, 385), (385, 384), (384, 398), (398, 362),
    (70, 63), (63, 105), (105, 66), (66, 107),
    (336, 296), (296, 334), (334, 293), (293, 300),
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314),
    (314, 405), (405, 321), (321, 375), (375, 291), (61, 185), (185, 40),
    (40, 39), (39, 37), (37, 0), (0, 267), (267, 269), (269, 270),
    (270, 409), (409, 291),
    (1, 2), (2, 98), (98, 327), (327, 2), (168, 6), (6, 197), (197, 195), (195, 5),
]

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


def parse_args():
    p = argparse.ArgumentParser("H200 de-identified generation with source-control + style-init")

    p.add_argument("--source_dir", type=str, required=True,
                   help="Identity/source images. Control maps are extracted from these.")
    p.add_argument("--style_dir", type=str, required=True,
                   help="Style/reference images. These are used as img2img init images.")
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--learner_weights", type=str, required=True)
    p.add_argument("--lora_path", type=str, required=True)
    p.add_argument("--face_landmarker_path", type=str, required=True)

    p.add_argument("--pretrained_model_name_or_path", type=str, default="sd-legacy/stable-diffusion-v1-5")
    p.add_argument("--face_controlnet_path", type=str, default="CrucibleAI/ControlNetMediaPipeFace")
    p.add_argument("--canny_controlnet_path", type=str, default="lllyasviel/sd-controlnet-canny")
    p.add_argument("--offline", action="store_true")

    p.add_argument("--resolution", type=int, default=768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_source_images", type=int, default=0)
    p.add_argument("--limit_total_images", type=int, default=0)
    p.add_argument("--inference_steps", type=int, default=32)
    p.add_argument("--guidance_scale", type=float, default=6.5)
    p.add_argument("--strength", type=float, default=0.45,
                   help="How strongly the STYLE init image affects the result. Higher -> more de-identified.")

    p.add_argument("--face_scale", type=float, default=0.95)
    p.add_argument("--canny_scale", type=float, default=0.10)
    p.add_argument("--face_end", type=float, default=1.0)
    p.add_argument("--canny_end", type=float, default=0.85)
    p.add_argument("--canny_low", type=int, default=100)
    p.add_argument("--canny_high", type=int, default=200)

    p.add_argument("--class_prompt", type=str, default="person face")
    p.add_argument("--customize_prefix", type=str, default="")
    p.add_argument("--customize_suffix", type=str,
                   default="a realistic human face, highly detailed photo, natural skin texture")
    p.add_argument("--prompt_alpha", type=float, default=0.0)

    p.add_argument("--style_pairing", type=str, default="random", choices=["random", "cycle", "same_index"])
    p.add_argument("--style_blend_alpha", type=float, default=0.20,
                   help="0 means use only source as init; 1 means use only style. For source-like de-id, try 0.10~0.30.")
    p.add_argument("--save_controls", action="store_true")
    p.add_argument("--save_pair_info", action="store_true")

    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    p.add_argument("--cpu_offload", action="store_true")
    p.add_argument("--attention_slicing", action="store_true")
    p.add_argument("--no_xformers", action="store_true")

    p.add_argument("--num_visualize", type=int, default=8)
    p.add_argument("--visualize_mode", type=str, default="random", choices=["random", "head"])

    p.add_argument("--use_gfpgan", action="store_true")
    p.add_argument("--gfpgan_model_path", type=str,
                   default="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth")

    return p.parse_args()


def get_torch_dtype(name: str):
    return torch.bfloat16 if name == "bf16" else torch.float16


def list_images(root: str) -> Iterable[Path]:
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            yield p


def resize_and_pad(pil_img: Image.Image, res: int) -> Image.Image:
    w, h = pil_img.size
    scale = float(res) / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (res, res), color=(0, 0, 0))
    x = (res - new_w) // 2
    y = (res - new_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


def draw_landmarks_on_image(rgb_image: np.ndarray, detection_result) -> np.ndarray:
    annotated_image = np.zeros(rgb_image.shape, dtype=np.uint8)
    h, w, _ = rgb_image.shape

    for face_landmarks in detection_result.face_landmarks:
        points = []
        for lm in face_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            points.append((x, y))
        for x, y in points:
            cv2.circle(annotated_image, (x, y), 1, (255, 255, 255), -1)
        for start_idx, end_idx in FACEMESH_CONTOURS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(annotated_image, points[start_idx], points[end_idx], (255, 255, 255), 1, cv2.LINE_AA)
    return annotated_image


def make_canny_map(rgb_image: np.ndarray, low: int, high: int) -> np.ndarray:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, low, high)
    return cv2.cvtColor(canny, cv2.COLOR_GRAY2RGB)


def load_learner(weights_path, args, pipe, device="cuda"):
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "prompt_learner" in ckpt and isinstance(ckpt["prompt_learner"], dict):
            state_dict = ckpt["prompt_learner"]
        elif "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    new_ckpt = OrderedDict({
        k.replace("_orig_mod.", "").replace("module.", ""): v
        for k, v in state_dict.items() if "ctx" in k
    })
    if "ctx" not in new_ckpt:
        raise RuntimeError("Prompt Learner checkpoint 中找不到 ctx。")

    ctx_shape = new_ckpt["ctx"].shape
    n_prompts = ctx_shape[1]
    n_ctx = ctx_shape[2]

    learner = PromptLearner(
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        classnames=[args.class_prompt],
        n_ctx=n_ctx,
        n_prompts=n_prompts,
        cls_pos="end",
        dtype=pipe.text_encoder.dtype,
        use_classname=False,
        customize_prefix=args.customize_prefix,
        customize_suffix=args.customize_suffix,
        reparam_samples=0,
    ).to(device)
    learner.load_state_dict(new_ckpt, strict=False)
    learner.to(device, dtype=pipe.text_encoder.dtype)
    learner.eval()
    with torch.no_grad():
        learner.fit(prefix=args.customize_prefix, suffix=args.customize_suffix)
    return learner.means, learner.stds


def sample_prompt_embedding(means, stds, seed_value, alpha=0.25, device="cuda", dtype=torch.bfloat16):
    np_seed(seed_value)
    epsilon = normal(loc=0, scale=1, size=means[0].shape).astype(np.float32)
    emb = torch.from_numpy(means[0] + alpha * epsilon * stds[0]).unsqueeze(0)
    return emb.to(device=device, dtype=dtype)


def _extract_state_dict(raw):
    if isinstance(raw, dict):
        if "lora" in raw and isinstance(raw["lora"], dict):
            return raw["lora"]
        if "state_dict" in raw and isinstance(raw["state_dict"], dict):
            return raw["state_dict"]
        return raw
    return raw


def add_and_load_lora_to_unet(unet, lora_path: str):
    """
    Safe LoRA loader for training checkpoints like lora_only.pt.
    It avoids the common adapter-name mismatch problem:
    training often saves LoRA keys under ".default.", while inference may create ".fp.".
    """
    raw = torch.load(lora_path, map_location="cpu")
    state_dict = _extract_state_dict(raw)

    clean_sd = OrderedDict()
    for k, v in state_dict.items():
        nk = k.replace("_orig_mod.", "").replace("module.", "")
        nk = nk.replace("unet.", "")
        clean_sd[nk] = v

    lora_keys = [k for k in clean_sd.keys() if ("lora_A" in k or "lora_B" in k)]
    if not lora_keys:
        raise RuntimeError("lora_only.pt 內沒有找到 LoRA 權重（lora_A / lora_B）。")

    first_a = None
    for k in lora_keys:
        v = clean_sd[k]
        if "lora_A" in k and hasattr(v, "shape") and len(v.shape) >= 2:
            first_a = v
            break
    if first_a is None:
        raise RuntimeError("無法從 LoRA checkpoint 推斷 rank。")

    rank = int(first_a.shape[0])

    adapter_name = "default"
    if any(".fp." in k for k in lora_keys):
        adapter_name = "fp"
    elif any(".default." in k for k in lora_keys):
        adapter_name = "default"

    print(f"[LoRA] checkpoint adapter_name detected: {adapter_name}")
    print(f"[LoRA] checkpoint lora keys: {len(lora_keys)} | rank={rank}")

    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights=True,
    )

    try:
        unet.add_adapter(config, adapter_name=adapter_name)
    except TypeError:
        unet.add_adapter(config)

    model_sd = unet.state_dict()

    loadable = OrderedDict()
    skipped = []

    def candidate_lora_keys(k: str):
        # Training checkpoints may save:
        #   ...to_q.lora_A.weight
        # but PEFT/diffusers inference modules expect:
        #   ...to_q.lora_A.default.weight
        # or another adapter name.
        cands = [k]
        cands.append(k.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight"))
        cands.append(k.replace(".lora_B.weight", f".lora_B.{adapter_name}.weight"))
        cands.append(k.replace(".lora_A.default.weight", ".lora_A.weight"))
        cands.append(k.replace(".lora_B.default.weight", ".lora_B.weight"))
        return list(dict.fromkeys(cands))

    for k, v in clean_sd.items():
        matched_key = None
        for ck in candidate_lora_keys(k):
            if ck in model_sd and hasattr(v, "shape") and model_sd[ck].shape == v.shape:
                matched_key = ck
                break

        if matched_key is not None:
            loadable[matched_key] = v
        elif ("lora_A" in k or "lora_B" in k):
            skipped.append(k)

    loadable_lora = [k for k in loadable.keys() if ("lora_A" in k or "lora_B" in k)]

    print(f"[LoRA] loadable lora keys: {len(loadable_lora)}")
    if skipped:
        print(f"[LoRA] skipped lora keys (first 10): {skipped[:10]}")

    if len(loadable_lora) == 0:
        sample_ckpt = lora_keys[:8]
        sample_model = [k for k in model_sd.keys() if ("lora_A" in k or "lora_B" in k)][:8]
        raise RuntimeError(
            "LoRA 沒有任何 key 成功對上，不能繼續生成，否則容易出現亂紋理。\n"
            f"Checkpoint sample keys: {sample_ckpt}\n"
            f"Model sample keys: {sample_model}"
        )

    missing, unexpected = unet.load_state_dict(loadable, strict=False)

    missing_lora = [k for k in missing if ("lora_A" in k or "lora_B" in k)]
    unexpected_lora = [k for k in unexpected if ("lora_A" in k or "lora_B" in k)]

    if missing_lora:
        print(f"[LoRA] missing lora keys after load (first 10): {missing_lora[:10]}")
    if unexpected_lora:
        print(f"[LoRA] unexpected lora keys after load (first 10): {unexpected_lora[:10]}")

    print("[LoRA] loaded safely.")

def add_title(img: Image.Image, title: str) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w, h + 36), (230, 230, 230))
    canvas.paste(img, (0, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), title, fill=(255, 0, 0))
    return canvas


def make_panel(images, titles, save_path):
    images = [add_title(im, t) for im, t in zip(images, titles)]
    w = sum(im.size[0] for im in images)
    h = max(im.size[1] for im in images)
    panel = Image.new("RGB", (w, h), (240, 240, 240))
    x = 0
    for im in images:
        panel.paste(im, (x, 0))
        x += im.size[0]
    panel.save(save_path)


def choose_style(style_list, idx, mode):
    if mode == "same_index":
        return style_list[idx % len(style_list)]
    if mode == "cycle":
        return style_list[idx % len(style_list)]
    return random.choice(style_list)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This script requires CUDA.")

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = "cuda"
    dtype = get_torch_dtype(args.dtype)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    out_img_dir = os.path.join(args.output_dir, "generated")
    os.makedirs(out_img_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "visualized")
    os.makedirs(vis_dir, exist_ok=True)
    ctrl_dir = os.path.join(args.output_dir, "controls")
    if args.save_controls:
        os.makedirs(ctrl_dir, exist_ok=True)

    source_list = list(list_images(args.source_dir))
    style_list = list(list_images(args.style_dir))
    if len(source_list) == 0:
        raise RuntimeError("No source images found.")
    if len(style_list) == 0:
        raise RuntimeError("No style images found.")
    if args.max_source_images > 0:
        source_list = source_list[:args.max_source_images]

    total = len(source_list)
    if args.visualize_mode == "head":
        vis_indices = set(range(min(args.num_visualize, total)))
    else:
        vis_indices = set(random.sample(range(total), min(args.num_visualize, total)))

    print(f"[Info] Source images: {len(source_list)}")
    print(f"[Info] Style images: {len(style_list)}")
    print(f"[Info] style_pairing={args.style_pairing} | style_blend_alpha={args.style_blend_alpha} | resolution={args.resolution} | strength={args.strength}")

    local_only = bool(args.offline)

    print("[1/6] Loading FaceMesh ControlNet...")
    face_cn = ControlNetModel.from_pretrained(
        args.face_controlnet_path,
        subfolder="diffusion_sd15",
        torch_dtype=dtype,
        local_files_only=local_only,
    )
   
    print("[2/6] Loading Canny ControlNet...")
    canny_cn = ControlNetModel.from_pretrained(
        args.canny_controlnet_path,
        torch_dtype=dtype,
        local_files_only=local_only,
    )
    controlnet = MultiControlNetModel([face_cn, canny_cn])

    print("[3/6] Loading SD1.5 Img2Img pipeline...")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        local_files_only=local_only,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="sde-dpmsolver++",
    )
    pipe.set_progress_bar_config(disable=True)

    if args.cpu_offload:
        print("[Info] Enabling CPU offload")
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)

    if args.attention_slicing:
        pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    if not args.no_xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("[Info] xFormers enabled.")
        except Exception as e:
            print(f"[Info] xFormers not available: {e}")
    try:
        pipe.unet.to(memory_format=torch.channels_last)
    except Exception:
        pass

    print("[4/6] Initializing MediaPipe Face Landmarker...")
    base_options = python.BaseOptions(model_asset_path=args.face_landmarker_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    print("[5/6] Loading LoRA...")
    add_and_load_lora_to_unet(pipe.unet, args.lora_path)

    print("[6/6] Loading PromptLearner...")
    means, stds = load_learner(args.learner_weights, args, pipe, device=device)

    face_enhancer = None
    if args.use_gfpgan:
        if GFPGANer is None:
            print("[Warning] gfpgan not installed, skip GFPGAN")
        else:
            try:
                face_enhancer = GFPGANer(
                    model_path=args.gfpgan_model_path,
                    upscale=1,
                    arch="clean",
                    channel_multiplier=2,
                    bg_upsampler=None,
                )
            except Exception as e:
                print(f"[Warning] GFPGAN failed to load: {e}")
                face_enhancer = None

    print("[Run] Start de-identified generation...")
    generated_count = 0
    pair_log_path = os.path.join(args.output_dir, "pairings.tsv")
    if args.save_pair_info:
        with open(pair_log_path, "w", encoding="utf-8") as f:
            f.write("source\tstyle\toutput\n")

    with torch.inference_mode():
        for idx, src_path in enumerate(tqdm(source_list, desc="Generating")):
            if args.limit_total_images > 0 and generated_count >= args.limit_total_images:
                print(f"[Info] Reached limit_total_images={args.limit_total_images}. Stop.")
                break

            style_path = choose_style(style_list, idx, args.style_pairing)

            try:
                src_pil = Image.open(src_path).convert("RGB")
                style_pil = Image.open(style_path).convert("RGB")
            except Exception as e:
                print(f"[Skip] File open failed: {repr(e)}")
                continue

            src_padded = resize_and_pad(src_pil, args.resolution)
            style_padded = resize_and_pad(style_pil, args.resolution)
            # source-like de-identification: keep source as the main init image,
            # but blend a small portion of style appearance into it.
            init_padded = Image.blend(src_padded, style_padded, alpha=args.style_blend_alpha)
            numpy_img = np.array(src_padded)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy_img)
            detection_result = detector.detect(mp_image)
            if not detection_result.face_landmarks:
                print(f"[Skip] No face detected: {src_path}")
                del src_pil, style_pil, src_padded, style_padded, numpy_img, mp_image
                continue

            face_map_numpy = draw_landmarks_on_image(numpy_img, detection_result)
            canny_map_numpy = make_canny_map(numpy_img, args.canny_low, args.canny_high)
            face_map = Image.fromarray(face_map_numpy).convert("RGB")
            canny_map = Image.fromarray(canny_map_numpy).convert("RGB")

            stem = Path(src_path).stem
            style_stem = Path(style_path).stem
            out_name = f"{stem}__style_{style_stem}.png"
            out_path = os.path.join(out_img_dir, out_name)
            visualize = idx in vis_indices
            seed_val = args.seed + idx

            if args.save_controls:
                face_map.save(os.path.join(ctrl_dir, f"{stem}_face_mesh.png"))
                canny_map.save(os.path.join(ctrl_dir, f"{stem}_canny.png"))

            prompt_emb = sample_prompt_embedding(
                means, stds, seed_val,
                alpha=args.prompt_alpha,
                device=device,
                dtype=pipe.text_encoder.dtype,
            )
            generator = torch.Generator(device=device).manual_seed(seed_val)

            result = pipe(
                prompt_embeds=prompt_emb,
                image=init_padded,  # blended init keeps source identity traits weaker but still source-like
                control_image=[face_map, canny_map],  # SOURCE drives structure
                strength=args.strength,
                num_inference_steps=args.inference_steps,
                guidance_scale=args.guidance_scale,
                controlnet_conditioning_scale=[args.face_scale, args.canny_scale],
                control_guidance_end=[args.face_end, args.canny_end],
                generator=generator,
            )
            img = result.images[0]

            if face_enhancer is not None:
                try:
                    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    _, _, enhanced_img_bgr = face_enhancer.enhance(
                        img_bgr, has_aligned=False, only_center_face=False, paste_back=True
                    )
                    img_restored = Image.fromarray(cv2.cvtColor(enhanced_img_bgr, cv2.COLOR_BGR2RGB))
                except Exception as e:
                    print(f"[Warning] GFPGAN enhance failed on {src_path.name}: {e}")
                    img_restored = img
            else:
                img_restored = img

            img_restored.save(out_path)
            generated_count += 1

            if args.save_pair_info:
                with open(pair_log_path, "a", encoding="utf-8") as f:
                    f.write(f"{src_path}\t{style_path}\t{out_path}\n")

            if visualize:
                sample_dir = os.path.join(vis_dir, f"{stem}__style_{style_stem}")
                os.makedirs(sample_dir, exist_ok=True)
                src_padded.save(os.path.join(sample_dir, "01_source.png"))
                style_padded.save(os.path.join(sample_dir, "02_style_reference.png"))
                init_padded.save(os.path.join(sample_dir, "03_blended_init.png"))
                face_map.save(os.path.join(sample_dir, "04_face_mesh.png"))
                canny_map.save(os.path.join(sample_dir, "05_canny.png"))
                img.save(os.path.join(sample_dir, "06_raw_generated.png"))
                img_restored.save(os.path.join(sample_dir, "07_restored.png"))
                make_panel(
                    images=[src_padded, style_padded, init_padded, face_map, canny_map, img, img_restored],
                    titles=["Source", "Style Ref", "Blended Init", "Face Mesh", "Canny", "Raw Gen", "Restored"],
                    save_path=os.path.join(sample_dir, "panel.png"),
                )

            del src_pil, style_pil, src_padded, style_padded, init_padded, numpy_img, mp_image, detection_result
            del face_map_numpy, canny_map_numpy, face_map, canny_map
            del prompt_emb, generator, result, img, img_restored
            if "img_bgr" in locals():
                del img_bgr
            if "enhanced_img_bgr" in locals():
                del enhanced_img_bgr
            torch.cuda.empty_cache()
            if idx % 100 == 0:
                gc.collect()

    print("\n[DONE]")
    print(f"Total generated images: {generated_count}")
    print(f"Generated images: {out_img_dir}")
    print(f"Visualized samples: {vis_dir}")
    if args.save_controls:
        print(f"Controls: {ctrl_dir}")
    if args.save_pair_info:
        print(f"Pair log: {pair_log_path}")


if __name__ == "__main__":
    main()
