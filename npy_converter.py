#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NPY文件转换为可直接查看的文件格式工具（完整内容版）
支持格式: 文本文件(.txt)、CSV文件(.csv)、JSON文件(.json)、图像文件(.png/.jpg)
"""

import numpy as np
import os
import sys
import json
import csv
import matplotlib.pyplot as plt
import argparse
from typing import Any, Dict, List, Optional

def load_npy_file(file_path: str) -> np.ndarray:
    """加载npy文件，支持包含Python对象的数组"""
    try:
        # 尝试不允许pickle加载
        return np.load(file_path, allow_pickle=False)
    except ValueError:
        # 如果失败，允许pickle加载（用于包含对象的数组）
        print("检测到包含Python对象的数组，将使用allow_pickle=True加载")
        return np.load(file_path, allow_pickle=True)
    except Exception as e:
        print(f"加载npy文件失败: {str(e)}")
        sys.exit(1)

def get_array_info(arr: np.ndarray) -> Dict[str, Any]:
    """获取数组的基本信息"""
    return {
        "形状": arr.shape,
        "维度": arr.ndim,
        "数据类型": str(arr.dtype),
        "元素总数": arr.size,
        "是否包含对象": arr.dtype == 'O'
    }

def convert_to_text(arr: np.ndarray, output_path: str, full_content: bool = False) -> None:
    """将npy数组转换为文本文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            # 写入数组信息
            info = get_array_info(arr)
            f.write("数组信息:\n")
            for key, value in info.items():
                f.write(f"  {key}: {value}\n")
            
            # 写入数组内容
            f.write("\n数组内容:\n")
            
            # 根据是否需要完整内容和数组大小决定处理方式
            if full_content or arr.size <= 10000:
                # 输出完整内容
                if arr.ndim == 0:
                    f.write(f"{arr}\n")
                elif arr.ndim == 1:
                    f.write(f"[{', '.join(map(str, arr))}]\n")
                else:
                    # 对于高维数组，逐行写入
                    for item in arr:
                        f.write(f"{item}\n")
            else:
                # 大数组且不强制完整输出时的处理
                f.write(f"注意: 数组过大({arr.size}个元素)，仅显示前10000个元素\n\n")
                count = 0
                for item in arr.flat:
                    if count >= 10000:
                        f.write("...\n")
                        break
                    f.write(f"{item}\n")
                    count += 1
        
        print(f"已成功转换为文本文件: {output_path}")
    except Exception as e:
        print(f"转换为文本文件失败: {str(e)}")

def convert_to_csv(arr: np.ndarray, output_path: str, full_content: bool = False) -> None:
    """将npy数组转换为CSV文件（适用于1D或2D数组）"""
    try:
        if arr.ndim not in (1, 2):
            print(f"CSV格式仅支持1D或2D数组，当前数组为{arr.ndim}D，无法转换")
            return
            
        # 检查数组大小，过大的数组可能不适合CSV格式
        if not full_content and arr.size > 100000:
            print(f"警告: 数组过大({arr.size}个元素)，可能生成非常大的CSV文件")
            confirm = input("是否继续? (y/n): ")
            if confirm.lower() != 'y':
                print("已取消CSV转换")
                return
            
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 1D数组转换为单列
            if arr.ndim == 1:
                for value in arr:
                    writer.writerow([value])
            # 2D数组直接写入
            else:
                for row in arr:
                    writer.writerow(row)
        
        print(f"已成功转换为CSV文件: {output_path}")
    except Exception as e:
        print(f"转换为CSV文件失败: {str(e)}")

def convert_to_json(arr: np.ndarray, output_path: str, full_content: bool = False) -> None:
    """将npy数组转换为JSON文件"""
    try:
        # 准备要保存的数据
        data = {
            "info": get_array_info(arr),
            "data": []
        }
        
        # 检查数组大小
        if not full_content and arr.size > 10000:
            data["info"]["注意"] = f"数组过大，仅保存前10000个元素"
            use_full = False
        else:
            use_full = True
        
        # 处理不同维度的数组
        if arr.ndim == 0:
            data["data"] = arr.item()
        else:
            # 决定是否使用完整数据
            if use_full:
                flattened = list(arr.flat)
            else:
                flattened = list(arr.flat[:10000])
            
            # 重塑为原始形状（如果可能）
            if arr.ndim == 1:
                data["data"] = flattened
            elif arr.ndim == 2:
                rows, cols = arr.shape
                if use_full or arr.size <= 10000:
                    data["data"] = [list(arr[i]) for i in range(rows)]
                else:
                    data["data"] = "数组过大，已扁平化存储"
                    data["flattened_data"] = flattened
            else:
                data["data"] = "高维数组已扁平化存储"
                data["flattened_data"] = flattened
        
        # 写入JSON文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"已成功转换为JSON文件: {output_path}")
    except Exception as e:
        print(f"转换为JSON文件失败: {str(e)}")

def convert_to_image(arr: np.ndarray, output_path: str) -> None:
    """将npy数组转换为图像文件（适用于2D或3D数组）"""
    try:
        if arr.ndim not in (2, 3):
            print(f"图像格式仅支持2D或3D数组，当前数组为{arr.ndim}D，无法转换")
            return
            
        # 检查是否为对象数组
        if arr.dtype == 'O':
            print("无法将包含对象的数组转换为图像")
            return
            
        # 处理数据类型，转换为适合图像的数据范围
        data = arr.copy()
        
        # 如果是浮点数，归一化到0-255
        if np.issubdtype(data.dtype, np.floating):
            data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-10) * 255
            data = data.astype(np.uint8)
        
        # 处理通道数
        if arr.ndim == 3:
            # 检查通道数是否为3(RGB)或4(RGBA)
            if data.shape[-1] not in (3, 4):
                print(f"3D数组需为RGB(3通道)或RGBA(4通道)格式，当前通道数为{data.shape[-1]}")
                return
        
        # 使用matplotlib保存图像
        plt.figure(figsize=(10, 10))
        plt.imshow(data)
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        print(f"已成功转换为图像文件: {output_path}")
    except Exception as e:
        print(f"转换为图像文件失败: {str(e)}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='将npy文件转换为可直接查看的格式')
    parser.add_argument('input_file', help='输入的npy文件路径')
    parser.add_argument('-f', '--format', choices=['txt', 'csv', 'json', 'png', 'jpg'], 
                      required=True, help='输出文件格式')
    parser.add_argument('-o', '--output', help='输出文件路径，不指定则使用输入文件名和指定格式')
    parser.add_argument('--full', action='store_true', 
                      help='输出完整内容，不进行元素数量限制（可能生成大文件）')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.input_file):
        print(f"错误: 输入文件不存在 - {args.input_file}")
        sys.exit(1)
    
    # 确定输出文件路径
    if not args.output:
        base_name = os.path.splitext(os.path.basename(args.input_file))[0]
        output_dir = os.path.dirname(args.input_file)
        output_path = os.path.join(output_dir, f"{base_name}.{args.format}")
    else:
        output_path = args.output
    
    # 加载npy文件
    arr = load_npy_file(args.input_file)
    
    # 显示数组信息
    print("数组信息:")
    info = get_array_info(arr)
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 对于大型数组，给出警告
    if args.full and arr.size > 100000:
        print(f"\n警告: 数组包含{arr.size}个元素，生成完整内容可能会:")
        print("  1. 占用大量磁盘空间")
        print("  2. 花费较长时间")
        print("  3. 导致查看工具无法打开")
        confirm = input("是否确认生成完整内容? (y/n): ")
        if confirm.lower() != 'y':
            print("已取消操作")
            sys.exit(0)
    
    # 根据选择的格式进行转换
    if args.format == 'txt':
        convert_to_text(arr, output_path, args.full)
    elif args.format == 'csv':
        convert_to_csv(arr, output_path, args.full)
    elif args.format == 'json':
        convert_to_json(arr, output_path, args.full)
    elif args.format in ['png', 'jpg']:
        convert_to_image(arr, output_path)

if __name__ == "__main__":
    main()
