#!/bin/bash

# Thêm đường dẫn gốc của project vào PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL

# Đặt biến cho đường dẫn tới model và thư mục output để dễ quản lý
MODEL_PATH="/media/gpus/Data/DICE/MedM-VL-CT-Chest-3B-en"
OUTPUT_DIR="/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/eval_patient89"

# Tạo thư mục output nếu chưa có
mkdir -p $OUTPUT_DIR

echo "Bắt đầu quá trình inference..."
echo "Model sẽ được tải từ: $MODEL_PATH"
echo "Kết quả sẽ được lưu tại: $OUTPUT_DIR"

# Chạy script inference
python lvlm/inference.py \
    --resume_from_checkpoint $MODEL_PATH \
    --model_dtype bfloat16 \
    --data_path /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/petct_train.json \
    --conv_version qwen2 \
    --image3d_path /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/DICExAI4LIFE/NPY_DATA \
    --output_dir $OUTPUT_DIR \
    --max_new_tokens 512 \
    --num_beams 1 \
    --temperature 0 \
    --batch_size 1

echo "Inference hoàn tất! Kết quả đã được lưu tại: $OUTPUT_DIR"