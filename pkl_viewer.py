import os
import sys
import pickle
import joblib
import numpy as np
import pprint
from typing import Any, Optional

def try_load_with_numpy(file_path: str) -> Optional[Any]:
    """尝试用numpy加载文件"""
    try:
        return np.load(file_path, allow_pickle=True)
    except Exception as e:
        return None

def try_load_with_joblib(file_path: str) -> Optional[Any]:
    """尝试用joblib加载文件"""
    try:
        return joblib.load(file_path)
    except Exception as e:
        return None

def try_load_with_pickle(file_path: str) -> Optional[Any]:
    """尝试用pickle加载文件，多种编码方式"""
    encodings = ['utf-8', 'latin1', 'bytes']
    for encoding in encodings:
        try:
            with open(file_path, 'rb') as f:
                return pickle.load(f, encoding=encoding)
        except Exception as e:
            continue
    return None

def try_load_with_dill(file_path: str) -> Optional[Any]:
    """尝试用dill加载文件（处理更复杂的Python对象）"""
    try:
        import dill
        with open(file_path, 'rb') as f:
            return dill.load(f)
    except ImportError:
        return None
    except Exception as e:
        return None

def load_file(file_path: str) -> Optional[Any]:
    """尝试用多种方式加载文件"""
    loaders = [
        try_load_with_numpy,
        try_load_with_joblib,
        try_load_with_pickle,
        try_load_with_dill
    ]
    
    for loader in loaders:
        data = loader(file_path)
        if data is not None:
            print(f"使用 {loader.__name__[8:]} 成功加载文件")  # 提取"numpy"、"joblib"等部分
            return data
    
    # 如果所有方法都失败，检查文件是否为文本格式
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            print("文件似乎是文本格式，显示前1000字符：")
            return f.read(1000) + ("..." if os.path.getsize(file_path) > 1000 else "")
    except Exception:
        pass
    
    print(f"无法识别文件格式: {file_path}")
    return None

def print_data_info(data: Any) -> None:
    """打印数据的基本信息"""
    print("\n数据基本信息:")
    print(f"类型: {type(data)}")
    
    if isinstance(data, dict):
        print(f"包含 {len(data)} 个键: {list(data.keys())[:10]}{'...' if len(data) > 10 else ''}")
    elif isinstance(data, (list, tuple, np.ndarray)):
        print(f"长度/形状: {len(data) if not isinstance(data, np.ndarray) else data.shape}")
        if len(data) > 0:
            print(f"第一个元素类型: {type(data[0])}")
    elif isinstance(data, str):
        print(f"文本长度: {len(data)} 字符")
    else:
        print(f"对象属性: {dir(data)[:10]}{'...' if len(dir(data)) > 10 else ''}")

def preview_data(data: Any, max_display: int = 1000) -> None:
    """预览数据内容"""
    print("\n数据预览:")
    
    if isinstance(data, dict):
        for i, (key, value) in enumerate(data.items()):
            if i >= 5:  # 最多显示5个键
                print("... 更多键未显示 ...")
                break
            print(f"\n键 [{i}]: {key}")
            print(f"值类型: {type(value)}")
            
            if isinstance(value, np.ndarray):
                print(f"数组形状: {value.shape}")
                print(f"数据类型: {value.dtype}")
                if value.size <= max_display:
                    print("数组内容:")
                    print(value)
                else:
                    print(f"数组前{max_display}个元素:")
                    print(value.flatten()[:max_display])
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                print(f"长度: {len(value)}")
                print(f"前5个元素: {value[:5]}{'...' if len(value) > 5 else ''}")
            else:
                print("值内容:")
                pprint.pprint(value)
    
    elif isinstance(data, (list, tuple)):
        print(f"总长度: {len(data)}")
        for i, item in enumerate(data[:min(5, len(data))]):
            print(f"\n元素 [{i}]:")
            print(f"类型: {type(item)}")
            pprint.pprint(item)
    
    elif isinstance(data, np.ndarray):
        print(f"数组形状: {data.shape}")
        print(f"数据类型: {data.dtype}")
        if data.size <= max_display:
            print("数组内容:")
            print(data)
        else:
            print(f"数组前{max_display}个元素:")
            print(data.flatten()[:max_display])
    
    else:
        pprint.pprint(data)

def main():
    """主函数"""
    print("增强型文件解析与查看工具 (支持多种格式)")
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("请输入文件路径: ")
    
    if not os.path.exists(file_path):
        print(f"错误: 文件不存在 - {file_path}")
        return
    
    if not os.path.isfile(file_path):
        print(f"错误: 不是一个文件 - {file_path}")
        return
    
    print(f"尝试加载文件: {file_path}")
    data = load_file(file_path)
    
    if data is None:
        return
    
    # 显示数据信息
    print_data_info(data)
    
    # 询问是否预览
    preview = input("\n是否预览数据内容? (y/n): ").strip().lower()
    if preview == 'y':
        preview_data(data)

if __name__ == "__main__":
    main()
