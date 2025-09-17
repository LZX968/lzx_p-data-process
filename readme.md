脚本功能说明
这个脚本提供了以下核心功能：
1. 文件信息获取

    自动检测 NPY 文件格式版本 (v1 或 v2)
    提取文件的基本信息，包括：
        形状 (shape) 和维度
        数据类型 (dtype)
        元素总数和文件大小
    支持不加载全部数据到内存的情况下获取元信息

2. 数据预览功能

    针对不同维度的数组提供不同的预览方式：
        标量：直接显示值
        一维数组：显示元素列表
        二维数组：以表格形式显示
        多维数组：显示第一个切片
    自动控制显示元素数量，避免输出过多内容

3. 数据可视化

    二维数组：作为图像显示，带颜色映射
    三维数组：支持指定切片索引，可视化特定切片
    对于图像数据 (3 维 RGB/A)，提供直观的图像预览

4. 两种使用模式

    交互式模式：无参数运行，通过命令行交互操作
    命令行模式：通过参数指定操作，适合脚本调用

使用方法

    交互式模式：直接运行脚本，无需参数

    python npy_viewer.py


命令行模式：指定文件路径和操作选项

    # 显示文件信息
    python npy_viewer.py data.npy

    # 显示文件信息并预览数据
    python npy_viewer.py data.npy --preview

    # 可视化二维数组
    python npy_viewer.py image2d.npy --visualize

    # 可视化三维数组的第5个切片
    python npy_viewer.py volume.npy --visualize --slice 5


依赖项
脚本需要以下 Python 库：

    numpy：核心依赖，用于处理 NPY 文件
    matplotlib：用于数据可视化
    argparse：用于命令行参数解析
    pathlib：用于文件路径处理

----------------------------------------------------------------------------------------------------------------------这个脚本可以将 npy 文件转换为多种易于查看的格式，具体包括：

    文本文件 (.txt)：适合查看任意维度的数组，会保存数组的基本信息和内容
    CSV 文件 (.csv)：适合查看 1D 或 2D 的数值数组，可用于 Excel 等表格软件打开
    JSON 文件 (.json)：适合查看任意维度数组，结构化保存数组信息和内容
    图像文件 (.png/.jpg)：适合查看 2D (灰度图) 或 3D (RGB/RGBA) 的图像数组

使用方法
基本命令格式：

bash

python npy_converter.py 输入文件路径 -f 输出格式 [-o 输出文件路径]


示例：

    转换为文本文件


bash

python npy_converter.py data.npy -f txt


    转换为 CSV 文件


bash

python npy_converter.py matrix.npy -f csv -o output.csv


    转换为 JSON 文件


bash

python npy_converter.py array.npy -f json



    转换为图像文件


bash

python npy_converter.py image.npy -f png


注意事项

    对于包含 Python 对象的数组，脚本会自动处理并尝试转换
    对于过大的数组，文本和 JSON 格式会有元素数量限制（默认 10000 个），可通过-m参数调整
    图像格式仅支持 2D (灰度) 或 3D (RGB/RGBA) 的数值数组
    CSV 格式最适合二维表格数据的查看


根据你的 smpl.npy 文件特点，建议先尝试转换为 JSON 或文本格式，这样可以更好地查看其中的结构和内容。    

------------------------------------------------------------------------------------------------------

python smpl_see.py /home/lzx/project/motionpro_data/Toy_Sequence/2024-07-29-09-58-38/smpl.npy -m /home/lzx/project/motionpro_data/models/SMPL_NEUTRAL.pkl
