import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import os
import argparse
import torch
from smplx import SMPL

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号

# SMPL模型的关节连接关系
SMPL_JOINT_CONNECTIONS = [
    [0, 1], [1, 4], [4, 7], [7, 10],  # 左腿
    [0, 2], [2, 5], [5, 8], [8, 11],  # 右腿
    [0, 3], [3, 6], [6, 9], [9, 12], [12, 15],  # 脊柱和头部
    [9, 13], [13, 16], [16, 18], [18, 20], [20, 22], # 左臂
    [9, 14], [14, 17], [17, 19], [19, 21], [21, 23],   # 右臂
]

def load_smpl_data(file_path):
    """加载SMPL数据"""
    try:
        data = np.load(file_path, allow_pickle=True).item()
        
        required_keys = ['betas', 'global_orient', 'body_pose', 'transl']
        for key in required_keys:
            if key not in data:
                raise ValueError(f"SMPL数据缺少必要的键: {key}")
                
        num_frames = len(data['global_orient'])
        if len(data['body_pose']) != num_frames or len(data['transl']) != num_frames:
            raise ValueError("SMPL参数序列长度不一致")
            
        print(f"成功加载SMPL数据: {num_frames}帧")
        return data, num_frames
    except Exception as e:
        print(f"加载SMPL数据失败: {str(e)}")
        raise

def load_smpl_model(model_path):
    """加载SMPL模型"""
    try:
        # 提取模型目录（因为model_path可能指向具体的pkl文件）
        if os.path.isfile(model_path):
            model_dir = os.path.dirname(model_path)
        else:
            model_dir = model_path
        
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"SMPL模型目录未找到: {model_dir}")
        
        print(f"从 {model_dir} 加载SMPL模型...")
        model = SMPL(
            model_path=model_dir,
            gender='neutral',
            batch_size=1,
            create_transl=False
        )
        return model
    except Exception as e:
        print(f"加载SMPL模型失败: {str(e)}")
        raise

def compute_joints(model, global_orient, body_pose, transl, betas):
    """使用smplx计算关节位置"""
    try:
        # 调整输入形状以匹配smplx要求
        global_orient = torch.tensor(global_orient).view(1, 1, 3).float()
        body_pose = torch.tensor(body_pose).view(1, -1, 3).float()
        transl = torch.tensor(transl).view(1, 3).float()
        betas = torch.tensor(betas).view(1, -1).float()
        
        # 计算关节位置
        output = model(
            betas=betas,
            global_orient=global_orient,
            body_pose=body_pose,
            transl=transl
        )
        
        return output.joints[0].detach().numpy()
    except Exception as e:
        print(f"计算关节位置失败: {str(e)}")
        raise

def create_animation(data, num_frames, model, save_path=None, fps=30):
    """创建动作序列动画（修复版）"""
    # 创建单个3D坐标轴（避免多子图渲染问题）
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 设置初始视角
    ax.view_init(elev=30, azim=45)
    
    # 计算坐标范围
    transl_data = data['transl']
    min_coords = np.min(transl_data, axis=0) - 0.5
    max_coords = np.max(transl_data, axis=0) + 0.5
    
    # 设置坐标轴
    ax.set_xlim(min_coords[0], max_coords[0])
    ax.set_ylim(min_coords[1], max_coords[1])
    ax.set_zlim(min_coords[2], max_coords[2])
    ax.set_xlabel('X轴')
    ax.set_ylabel('Y轴')
    ax.set_zlabel('Z轴')
    ax.set_title('SMPL动作可视化')
    
    # 初始化关节和骨骼
    joints, = ax.plot([], [], [], 'o', markersize=5, color='red', label='关节')
    bones = [ax.plot([], [], [], '-', linewidth=2, color='blue')[0] for _ in SMPL_JOINT_CONNECTIONS]
    
    # 帧计数器文本
    frame_text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes)
    
    def init():
        """初始化函数"""
        joints.set_data([], [])
        joints.set_3d_properties([])
        
        for bone in bones:
            bone.set_data([], [])
            bone.set_3d_properties([])
            
        frame_text.set_text("")
        return [joints] + bones + [frame_text]
    
    def update(frame):
        """更新每一帧"""
        # 获取当前帧参数
        global_orient = data['global_orient'][frame]
        body_pose = data['body_pose'][frame]
        transl = data['transl'][frame]
        betas = data['betas']
        
        # 计算关节位置
        joints_3d = compute_joints(model, global_orient, body_pose, transl, betas)
        
        # 更新关节
        x = joints_3d[:, 0]
        y = joints_3d[:, 1]
        z = joints_3d[:, 2]
        joints.set_data(x, y)
        joints.set_3d_properties(z)
        
        # 更新骨骼
        for i, (j1, j2) in enumerate(SMPL_JOINT_CONNECTIONS):
            bones[i].set_data([x[j1], x[j2]], [y[j1], y[j2]])
            bones[i].set_3d_properties([z[j1], z[j2]])
        
        # 更新帧文本
        frame_text.set_text(f'帧: {frame}/{num_frames-1}')
        
        return [joints] + bones + [frame_text]
    
    # 创建动画（关键修复：禁用blit）
    anim = FuncAnimation(
        fig, update, frames=num_frames,
        init_func=init, interval=1000/fps,
        blit=False  # 禁用blit以避免3D视图错误
    )
    
    # 显示或保存
    if save_path:
        print(f"正在保存动画到 {save_path}...")
        anim.save(save_path, fps=fps, extra_args=['-vcodec', 'libx264'])
        print("动画保存完成")
    else:
        plt.legend()
        plt.tight_layout()
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='修复版SMPL模型动作可视化工具')
    parser.add_argument('input_file', help='包含SMPL参数的npy文件路径')
    parser.add_argument('-m', '--model', help='SMPL模型文件或目录路径')
    parser.add_argument('-o', '--output', help='保存动画的路径（可选，如output.mp4）')
    parser.add_argument('-f', '--fps', type=int, default=15, help='动画帧率（降低以提高性能）')
    parser.add_argument('-s', '--start', type=int, default=0, help='开始帧')
    parser.add_argument('-e', '--end', type=int, default=None, help='结束帧')
    
    args = parser.parse_args()
    
    # 加载数据
    data, num_frames = load_smpl_data(args.input_file)
    
    # 处理帧范围
    start_frame = max(0, min(args.start, num_frames-1))
    end_frame = num_frames if args.end is None else min(args.end, num_frames)
    
    if start_frame > 0 or end_frame < num_frames:
        print(f"仅可视化帧范围: {start_frame} 到 {end_frame-1}")
        data['global_orient'] = data['global_orient'][start_frame:end_frame]
        data['body_pose'] = data['body_pose'][start_frame:end_frame]
        data['transl'] = data['transl'][start_frame:end_frame]
        num_frames = end_frame - start_frame
    
    # 加载模型
    model = load_smpl_model(args.model)
    
    # 创建动画
    create_animation(data, num_frames, model, args.output, args.fps)

if __name__ == "__main__":
    main()
