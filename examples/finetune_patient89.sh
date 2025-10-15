export PYTHONPATH=$PYTHONPATH:/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL
export TRANSFORMERS_CACHE="./cache_dir_hf"
export HF_HOME="./cache_dir_hf" # Thêm cả biến này để đảm bảo tương thích

# Tạo thư mục cache nếu nó chưa tồn tại
mkdir -p $TRANSFORMERS_CACHE

deepspeed --include localhost:0 --master_port 29501 lvlm/train.py \
    --deepspeed examples/zero2.json \
    --cache_dir_hf $TRANSFORMERS_CACHE \
    --llm_attn_implementation "eager" \
    --data_path /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/finetune_data.json \
    --conv_version qwen2 \
    --image3d_path /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/ \
    --training_recipe common \
    --tune_type_llm lora \
    --llm_lora_r 128 \
    --llm_lora_alpha 256 \
    --llm_lora_dropout 0.05 \
    --llm_lora_bias none \
    --tune_type_encoder_image frozen \
    --tune_type_connector_image full \
    --bf16 True \
    --gradient_checkpointing True \
    --output_dir /media/gpus/Data/DICE/MedM-VL-CT-Chest-3B-en-finetune \
    --resume_from_checkpoint /media/gpus/Data/DICE/MedM-VL-CT-Chest-3B-en \
    --dataloader_num_workers 32 \
    --dataloader_pin_memory True \
    --dataloader_persistent_workers True \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-4 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --eval_strategy no \
    --save_strategy "epoch" \
    --report_to tensorboard \
    --logging_steps 1