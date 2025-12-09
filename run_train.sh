#!/bin/bash


model_name="CompVis/stable-diffusion-v1-4"
datasets=("CELEB-BASE" "CELEB-CORR")
ranks=(4 4)
for i in "${!datasets[@]}"; do
    dataset="${datasets[$i]}"
    rank="${ranks[$i]}"
    echo "Running with dataset=$dataset rank=$rank"
    start=$(date +%s)
    python linear_train_text_to_image_lora.py \
        --pretrained_model_name_or_path "$model_name" \
        --dataset_name "${dataset}" \
        --output_dir "sd14/${dataset}" \
        --seed 420 \
        --train_batch_size 2 \
        --max_train_steps 100 \
        --logging_dir logs \
        --rank $rank \
        --learning_rate 1e-5 
    end=$(date +%s)
    runtime=$((end - start))
done