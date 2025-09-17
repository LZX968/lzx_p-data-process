## Installation

```
conda create -n RGBP_G1 python=3.8
```

```
conda activate RGBP_G1
```

```
pip3 install torch torchvision torchaudio
```

```
pip install numpy smplx scipy scikit-learn icecream opencv-python matplotlib joblib trimesh chumpy
```

```
conda install -c conda-forge pinocchio
```



## Process Pressure Data Example

- 下载SMPL文件夹放入data/data/路径下
- 路径说明

MotionPRO数据集示例路径：

```
‘data/data/MotionPRO/MotionPRO_example/csy/2024-07-29-09-58-38’
```

该路径下 ‘pressure.npz’ 文件为GT 压力数据，‘smpl.npy’ 为GT smpl数据

- 运行示例程序

```
python dataset.py
```

输出的pressure_offset即为双脚压力偏移量，pressure_offset范围为[0,1]，pressure_offset=0时表示完全左腿支撑，pressure_offset=1时表示完全右腿支撑，pressure_offset极大时表示无接触（**此处可查看dataset.py文件第338行理解pressure_offset计算公式**）

- 若要查看带bounding box的压力数据，将dataset.py中第480行代码

```
motionpro.load_pressure(file_name='pressure.npz', save_pressure_fig=False)
```

中的save_pressure_fig=False改为save_pressure_fig=True后再运行 

```
python dataset.py
```

**！注意：运行该步骤，会生成大量压力图片，不建议在服务器上运行，仅供本地检查数据效果使用**



- **NOTE：pressure_offset计算公式解读**

offset = (k*σ+rp) / (σ + lp + rp) 

其中，rp为右脚压力之和，lp为左脚压力之和，σ为一个极小值（趋近于0），k为常数。

rp=0且lp≠0时，此时左脚触地，右脚悬空，offset=(k*σ) / (σ + lp )趋近于0；

lp=0且rp≠0时，此时右脚触地，左脚悬空，offset=(k*σ+rp) / (σ + rp)趋近于1；

rp=0且lp=0时，此时双脚都无接触，offset=k；



## Troubleshooting

出现报错信息如下

```
chumpy/**init**.py", line 11, in <module>
from numpy import bool, int, float, complex, object, unicode, str, nan, inf
ImportError: cannot import name 'bool' from 'numpy'
```

找到chumpy的**init.py**文件，例如

```
~/anaconda3/envs/RGBP_G1/lib/python3.8/site-packages/chumpy/__init__.py
```

将第11行修改为如下

```
try:
    from numpy import bool, int, float, complex, object, unicode, str, nan, inf
except ImportError:

    from numpy import bool_, int_, float_, complex_, object_, str_, nan, inf
    bool = bool_
    int = int_
    float = float_
    complex = complex_
    object = object_
    str = str_
    unicode = str_  # Python 3中unicode就是str
```



