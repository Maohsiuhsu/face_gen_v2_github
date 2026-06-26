#!/bin/bash
export PYTHONPATH=/root/sun/face_gen_v2:$PYTHONPATH
unset CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

accelerate launch --num_processes 1 --gpu_ids 0 train_face_h200.py \
  --pretrained_model_name_or_path sd-legacy/stable-diffusion-v1-5 \
  --train_data_dir /root/sun/face/ffhq/images1024x1024 \
  --face_landmarker_model_path /root/sun/face_gen_v2/train/face_landmarker.task \
  --output_dir /root/sun/face_gen_v2/model_weights/H200 \
  --resolution 768 \
  --train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --reparam_samples 2 \
  --max_train_steps 30000 \
  --validation_split 0.02 \
  --max_validation_batches 8 \
  --lora_rank 16 \
  --learning_rate 1e-4 \
  --lora_learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 500 \
  --mixed_precision bf16 \
  --checkpointing_steps 2000 \
  --validation_steps 1000 \
  --logging_steps 20 \
  --dataloader_num_workers 8 \
  --prefetch_factor 4