#!/bin/bash

# 设置输入和输出目录
INPUT_DIR="/groupshare_1/med_pnet/207file/images_A2"
OUTPUT_DIR="/groupshare_1/med_pnet/pancreas_shape_totalseg/207"

# 确保输出目录存在
mkdir -p $OUTPUT_DIR

# 计算总文件数
total_files=$(ls $INPUT_DIR/*.nii.gz | wc -l)
current_file=0

# 遍历输入目录中的所有 nii.gz 文件
for input_file in $INPUT_DIR/*.nii.gz; do
    # 更新当前处理的文件计数
    ((current_file++))
    
    # 获取文件名（不包含路径）
    filename=$(basename "$input_file")
    
    # 显示进度
    echo "正在处理: $filename ($current_file / $total_files)"
    
    # 运行 TotalSegmentator
    CUDA_VISIBLE_DEVICES='3' TotalSegmentator \
        -i "$input_file" \
        -o "$OUTPUT_DIR/$filename" \
        --ml \
        -rs pancreas
    
    # 计算完成百分比
    percentage=$((current_file * 100 / total_files))
    echo "进度: $percentage% ($current_file/$total_files 完成)"
    echo "----------------------------------------"
done

echo "所有文件处理完成！"
