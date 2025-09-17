#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NPY文件解析与查看工具
=====================================
功能：
- 解析Numpy二进制格式(.npy)文件
- 显示文件基本信息
- 提供数据预览功能
- 支持不同维度数组的可视化查看
"""

import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from typing import Union, Dict, Any, Optional
import argparse
from pathlib import Path


def get_npy_info(file_path: str) -> Dict[str, Any]:
    """获取NPY文件的基本信息"""
    try:
        # 先尝试简单加载获取信息（对于包含对象的数组更可靠）
        data = np.load(file_path, allow_pickle=True)
        
        # 构建信息字典
        info = {
            '文件路径': file_path,
            '文件大小': f"{os.path.getsize(file_path) / (1024 * 1024):.2f} MB",
            '形状': data.shape,
            '维度': data.ndim,
            '数据类型': data.dtype,
            '元素总数': np.prod(data.shape),
            '是否为多维数组': data.ndim > 1,
            '是否包含对象': data.dtype == 'O'
        }
        
        return info
    
    except Exception as e:
        print(f"获取文件信息时出错: {e}")
        return {}


def preview_npy_data(file_path: str, max_display: int = 100) -> None:
    """预览NPY文件的数据内容"""
    try:
        # 加载数据，允许加载pickle对象
        data = np.load(file_path, allow_pickle=True)
        
        print(f"\n数据预览 (最多显示{max_display}个元素):")
        
        # 根据数组维度选择预览方式
        if data.ndim == 0:
            # 标量
            print(f"标量值: {data}")
        
        elif data.ndim == 1:
            # 一维数组
            if len(data) <= max_display:
                print(f"完整数组: {data}")
            else:
                print(f"前{max_display}个元素: {data[:max_display]}...")
        
        elif data.ndim == 2:
            # 二维数组 (表格形式预览)
            rows, cols = data.shape
            display_rows = min(rows, max_display // cols) if cols > 0 else max_display
            if rows <= display_rows and cols <= max_display:
                print(f"完整二维数组:\n{data}")
            else:
                print(f"前{display_rows}行预览:\n{data[:display_rows]}")
        
        else:
            # 三维及以上数组
            print(f"多维数组 ({data.ndim}维) 预览:")
            # 显示第一个切片
            print(f"第一个切片 (axis=0):\n{data[0]}")
            
            # 如果是图像数据(3维且最后一维为3或4)，尝试可视化
            if data.ndim == 3 and (data.shape[-1] in [3, 4]):
                try:
                    plt.figure(figsize=(8, 6))
                    plt.imshow(data[0])
                    plt.title("图像预览")
                    plt.axis('off')
                    plt.tight_layout()
                    plt.show()
                except:
                    print("图像可视化失败")
    
    except Exception as e:
        print(f"预览数据时出错: {e}")


def visualize_npy(file_path: str, slice_idx: int = 0) -> None:
    """可视化NPY文件数据"""
    try:
        data = np.load(file_path, allow_pickle=True)
        
        # 检查是否为数值数组
        if data.dtype == 'O':
            print("无法可视化包含对象的数组")
            return
        
        if data.ndim == 2:
            # 二维数组作为图像显示
            plt.figure(figsize=(10, 8))
            plt.imshow(data, cmap='viridis')
            plt.colorbar(label='值')
            plt.title('二维数组可视化')
            plt.xlabel('列')
            plt.ylabel('行')
            plt.tight_layout()
            plt.show()
        
        elif data.ndim == 3:
            # 三维数组，显示指定切片
            if slice_idx >= data.shape[0]:
                slice_idx = 0
            plt.figure(figsize=(10, 8))
            plt.imshow(data[slice_idx], cmap='viridis')
            plt.colorbar(label='值')
            plt.title(f'三维数组切片可视化 (切片 {slice_idx}/{data.shape[0]})')
            plt.xlabel('列')
            plt.ylabel('行')
            plt.tight_layout()
            plt.show()
        
        else:
            print(f"不支持{data.ndim}维数组的可视化")
    
    except Exception as e:
        print(f"可视化时出错: {e}")


def main():
    """主函数"""
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='NPY文件解析与查看工具')
    parser.add_argument('file_path', help='NPY文件路径')
    parser.add_argument('--preview', action='store_true', help='预览数据内容')
    parser.add_argument('--visualize', action='store_true', help='可视化数据')
    parser.add_argument('--slice', type=int, default=0, help='三维数组的切片索引')
    parser.add_argument('--allow-pickle', action='store_true', 
                      help='允许加载包含Python对象的数组（可能有安全风险）')
    
    # 解析命令行参数
    if len(sys.argv) == 1:
        # 没有参数，显示交互式界面
        print("NPY文件解析与查看工具 (交互式模式)")
        file_path = input("请输入NPY文件路径: ")
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return
        
        # 显示信息
        info = get_npy_info(file_path)
        for k, v in info.items():
            print(f"{k}: {v}")
        
        # 询问是否预览数据
        preview = input("是否预览数据内容? (y/n): ").lower() == 'y'
        if preview:
            preview_npy_data(file_path)
        
        # 询问是否可视化
        if info.get('维度', 0) in [2, 3] and not info.get('是否包含对象', False):
            visualize = input("是否可视化数据? (y/n): ").lower() == 'y'
            if visualize:
                if info['维度'] == 3:
                    slice_idx = int(input(f"请输入切片索引 (0-{info['形状'][0]-1}): "))
                    visualize_npy(file_path, slice_idx)
                else:
                    visualize_npy(file_path)
        elif info.get('是否包含对象', False):
            print("包含对象的数组无法可视化")
    else:
        # 命令行模式
        args = parser.parse_args()
        file_path = args.file_path
        
        if not os.path.exists(file_path):
            print(f"错误: 文件不存在 - {file_path}")
            return
        
        # 显示文件信息
        info = get_npy_info(file_path)
        print("NPY文件信息:")
        for k, v in info.items():
            print(f"{k}: {v}")
        
        # 预览数据
        if args.preview:
            preview_npy_data(file_path)
        
        # 可视化数据
        if args.visualize:
            if info.get('是否包含对象', False):
                print("无法可视化包含对象的数组")
            else:
                visualize_npy(file_path, args.slice)


if __name__ == "__main__":
    main()
