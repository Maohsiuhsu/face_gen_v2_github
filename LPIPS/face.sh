#!/bin/bash
# Formosa/H200 Face SOTA 評測一鍵版
# 功能：保留原本用法，並自動尋找本機 CLIP / NIQE；找不到就自動跳過該指標。

set -e

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/formosa/formosa8T/sun/H200/microvit:${PYTHONPATH:-}

# ======================== 主要設定區 ========================
EXP_NAME="de30"

GT_DIR="/home/formosa/formosa4T1/face/ffhq/images1024x1024"
PRED_DIR="/home/formosa/formosa8T/sun/H200/face_gen_v2/gen_dataset/H200_best-de30/generated"

FACE_PY="/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS/face.py"
LANDMARKER_TASK="/home/formosa/formosa8T/sun/H200/face_gen_v2/train/face_landmarker.task"
FACE_CLS_WEIGHTS="/home/formosa/formosa8T/sun/H200/microvit/model_weights/FACE_H200/microvit_1/model_best.pth.tar"

OUT_DIR="/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS"
SUMMARY_CSV="${OUT_DIR}/face_sota.csv"
DETAIL_CSV="${OUT_DIR}/face_sota_detail.csv"

MATCH_MODE="prefix"
PREFIX_REGEX="(?:train_)?([0-9]{5})"
BATCH_SIZE=8
IMG_SIZE=512

# 若只想小跑測試，可在執行前加：MAX_PAIRS=50 ./face_formosa_auto_find.sh
MAX_PAIRS=${MAX_PAIRS:-0}
# ============================================================

# 如果 PRED_DIR 填到實驗資料夾本層，且底下有 generated，就自動補成 generated。
if [ -d "$PRED_DIR/generated" ]; then
  PRED_DIR="$PRED_DIR/generated"
fi

mkdir -p "$OUT_DIR"

# ================= 自動尋找本機 CLIP / NIQE =================
# CLIP：優先找本機資料夾；找不到就用 Hugging Face cache repo id 嘗試 local cache。
CLIP_PATH=""

for p in \
  "/home/formosa/formosa8T/sun/H200/models/clip-vit-base-patch32" \
  "/home/formosa/formosa8T/sun/models/clip-vit-base-patch32" \
  "/home/formosa/formosa8T/sun/H200/clip-vit-base-patch32" \
  "/home/formosa/formosa8T/sun/clip-vit-base-patch32" \
  "/home/formosa/.cache/huggingface/hub/models--openai--clip-vit-base-patch32"
do
  if [ -d "$p" ]; then
    if [ -d "$p/snapshots" ]; then
      CLIP_PATH="$(ls -dt "$p"/snapshots/* 2>/dev/null | head -n 1 || true)"
    else
      CLIP_PATH="$p"
    fi
    if [ -n "$CLIP_PATH" ]; then
      break
    fi
  fi
done

# 若沒找到實體資料夾，交給 face.py 用 local cache 嘗試載入；失敗會自動跳過 CLIP。
if [ -z "$CLIP_PATH" ]; then
  CLIP_PATH="openai/clip-vit-base-patch32"
fi

# NIQE：自動找 niqe npz；找不到就自動 --skip_niqe。
NIQE_NPZ=""

for p in \
  "/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS/niqe_pris_params.npz" \
  "/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS/niqe_params.npz" \
  "/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS/niqe_modelparameters.npz" \
  "/home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS/niqe_pris_params_512.npz"
do
  if [ -f "$p" ]; then
    NIQE_NPZ="$p"
    break
  fi
done

# 常見檔名找不到時，再小範圍搜尋一次。
if [ -z "$NIQE_NPZ" ]; then
  NIQE_NPZ="$(find \
    /home/formosa/formosa8T/sun/H200/face_gen_v2/LPIPS \
    /home/formosa/formosa8T/sun/H200 \
    /home/formosa/.cache \
    -type f \( -iname '*niqe*.npz' -o -iname '*pris*.npz' \) \
    2>/dev/null | head -n 1 || true)"
fi

EXTRA_ARGS=()

if [ -n "$CLIP_PATH" ]; then
  EXTRA_ARGS+=(--clip_model "$CLIP_PATH")
  EXTRA_ARGS+=(--clip_local_only)
else
  EXTRA_ARGS+=(--skip_clip)
fi

if [ -n "$NIQE_NPZ" ]; then
  EXTRA_ARGS+=(--niqe_backend npz)
  EXTRA_ARGS+=(--niqe_npz_path "$NIQE_NPZ")
else
  EXTRA_ARGS+=(--skip_niqe)
fi

if [ "$MAX_PAIRS" != "0" ]; then
  EXTRA_ARGS+=(--max_pairs "$MAX_PAIRS")
fi
# ============================================================

# ======================== 防呆檢查 ========================
if [ ! -f "$FACE_PY" ]; then
  echo "[Error] 找不到 face.py：$FACE_PY"
  exit 1
fi

if [ ! -d "$GT_DIR" ]; then
  echo "[Error] 找不到 GT_DIR：$GT_DIR"
  exit 1
fi

if [ ! -d "$PRED_DIR" ]; then
  echo "[Error] 找不到 PRED_DIR：$PRED_DIR"
  exit 1
fi

if [ ! -f "$LANDMARKER_TASK" ]; then
  echo "[Warning] 找不到 FaceLandmarker task，Landmark 指標可能會跳過：$LANDMARKER_TASK"
fi

if [ ! -f "$FACE_CLS_WEIGHTS" ]; then
  echo "[Warning] 找不到 MicroViT 權重，真假臉分類器會跳過：$FACE_CLS_WEIGHTS"
  FACE_CLS_WEIGHTS=""
fi
# ============================================================

echo "================ 開始 Face SOTA 指標評測 ================"
echo "GPU       : $CUDA_VISIBLE_DEVICES"
echo "EXP_NAME  : $EXP_NAME"
echo "GT_DIR    : $GT_DIR"
echo "PRED_DIR  : $PRED_DIR"
echo "CLIP_PATH : $CLIP_PATH"
if [ -n "$NIQE_NPZ" ]; then
  echo "NIQE_NPZ  : $NIQE_NPZ"
else
  echo "NIQE_NPZ  : not found, skip NIQE"
fi
echo "OUT_CSV   : $SUMMARY_CSV"
echo "DETAIL    : $DETAIL_CSV"
if [ "$MAX_PAIRS" != "0" ]; then
  echo "MAX_PAIRS : $MAX_PAIRS"
fi
echo "========================================================="

python "$FACE_PY" \
  --gt_path "$GT_DIR" \
  --pred_path "$PRED_DIR" \
  --match_mode "$MATCH_MODE" \
  "${EXTRA_ARGS[@]}" \
  --landmarker_task "$LANDMARKER_TASK" \
  --id_models arcface \
  --arcface_model_name buffalo_l \
  --arcface_model_root /home/formosa/.insightface \
  --arcface_det_size 640 \
  --face_classifier_weights "$FACE_CLS_WEIGHTS" \
  --face_classifier_model microvit_1 \
  --face_classifier_img_size 224 \
  --face_classifier_fake_idx 0 \
  --face_classifier_thr 0.4 \
  --exp_name "$EXP_NAME" \
  --prefix_regex "$PREFIX_REGEX" \
  --save_csv "$SUMMARY_CSV" \
  --detail_csv "$DETAIL_CSV" \
  --batch_size "$BATCH_SIZE" \
  --img_size "$IMG_SIZE"

echo "================ Face SOTA 指標評測結束 ================"
