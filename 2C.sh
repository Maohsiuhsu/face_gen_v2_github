#!/bin/bash 保留ID
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True





# 執行 Python 腳本 (請確保檔名與你的 Python 檔一致，例如 face_gen_full.py)
python3 2C.py \
  --source_dir /home/formosa/formosa4T1/face/ffhq/images1024x1024 \
  --style_dir /home/formosa/formosa4T1/face/celeba_hq/images/train \
  --output_dir /home/formosa/formosa8T/sun/H200/face_gen_v2/gen_dataset/H200_best-de20 \
  --learner_weights /home/formosa/formosa8T/sun/H200/face_gen_v2/model_weights/H200_syncflip/checkpoint-30000/prompt_learner.pt \
  --lora_path /home/formosa/formosa8T/sun/H200/face_gen_v2/model_weights/H200_syncflip/checkpoint-30000/lora_only.pt \
  --face_landmarker_path /home/formosa/formosa8T/sun/H200/face_gen_v2/train/face_landmarker.task \
  --pretrained_model_name_or_path sd-legacy/stable-diffusion-v1-5 \
  --face_controlnet_path CrucibleAI/ControlNetMediaPipeFace \
  --canny_controlnet_path lllyasviel/sd-controlnet-canny \
  --resolution 768 \
  --limit_total_images 1000 \
  --inference_steps 40 \
  --guidance_scale 4.8 \
  --strength 0.50 \
  --prompt_alpha 0.14 \
  --face_scale 0.95 \
  --canny_scale 0.12 \
  --style_blend_alpha 0.20 \
  --style_pairing random \
  --save_controls \
  --save_pair_info \
  --seed 123




#!/bin/bash 去識別化


# python3 2C.py \
#   --source_dir /root/sun/face/ffhq/images1024x1024 \
#   --style_dir /root/sun/face/celeba_hq/images/train \
#   --output_dir /root/sun/face_gen_v2/gen_dataset/H200_2_deid042-test \
#   --learner_weights /root/sun/face_gen_v2/model_weights/H200_syncflip/checkpoint-30000/prompt_learner.pt \
#   --lora_path /root/sun/face_gen_v2/model_weights/H200_syncflip/checkpoint-30000/lora_only.pt \
#   --face_landmarker_path /root/sun/face_gen_v2/train/face_landmarker.task \
#   --pretrained_model_name_or_path sd-legacy/stable-diffusion-v1-5 \
#   --face_controlnet_path CrucibleAI/ControlNetMediaPipeFace \
#   --canny_controlnet_path lllyasviel/sd-controlnet-canny \
#   --offline \
#   --resolution 768 \
#   --limit_total_images 10000 \
#   --inference_steps 40 \
#   --guidance_scale 4.8 \
#   --strength 0.42 \
#   --prompt_alpha 0.14 \
#   --face_scale 0.95 \
#   --canny_scale 0.12 \
#   --style_blend_alpha 0.14 \
#   --style_pairing random \
#   --save_controls \
#   --save_pair_info \
#   --seed 123