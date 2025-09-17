import os
import numpy as np
import torch
import smplx
import pickle
from config import *
from motionlib import *
import cv2
import joblib
import lib.articulate as art
from lib.stability.stability import StabilityMetrics

import matplotlib
matplotlib.use('Agg')  # 必须在 import matplotlib.pyplot 之前设置
import matplotlib.pyplot as plt


def save_figure(f, color_image, pressure_dir):
    pressure_dir = os.path.join(pressure_dir, 'pressure')
    if not os.path.exists(pressure_dir):
        os.makedirs(pressure_dir)

    # 保存带有 bounding box 的图片
    filename = f"frame_{f}_contact_region.jpg"
    save_path = os.path.join(pressure_dir, filename)
    cv2.imwrite(save_path, color_image)
    print(f"Pressure figure saved to: {save_path}")


def visualize_pressure_regions(frame_idx, lpressure, rpressure, save_path=None):
    """
    可视化左脚和右脚的压力图像
    
    Args:   
        frame_idx: int, 帧索引
        lpressure: np.array, 左脚压力图像
        rpressure: np.array, 右脚压力图像  
        save_path: str, 保存路径 (可选)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 绘制左脚压力图
    im1 = axes[1].imshow(lpressure, cmap='hot', interpolation='nearest')
    axes[1].set_title(f'Left Foot Pressure - Frame {frame_idx}')
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    plt.colorbar(im1, ax=axes[1], label='Pressure Value')
    
    # 绘制右脚压力图
    im2 = axes[0].imshow(rpressure, cmap='hot', interpolation='nearest')
    axes[0].set_title(f'Right Foot Pressure - Frame {frame_idx}')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    plt.colorbar(im2, ax=axes[0], label='Pressure Value')

    # 添加压力统计信息
    left_sum = np.sum(lpressure)
    right_sum = np.sum(rpressure)
    
    fig.suptitle(f'Pressure Distribution - Frame {frame_idx}\n'
                f'Left Sum: {left_sum:.2f} | '
                f'Right Sum: {right_sum:.2f}', 
                fontsize=14)
    
    plt.tight_layout()
    
    pressure_dir = os.path.join(save_path, 'pressure_single')
    if not os.path.exists(pressure_dir):
        os.makedirs(pressure_dir)
        
    if save_path:
        fig_path = os.path.join(pressure_dir, f"frame_{frame_idx}_contact_region.jpg")
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Pressure visualization saved to: {fig_path}")
    else:
        plt.show()
    
    plt.close()


def compute_contact_region(point1, point2):
    """
    :param image_array: np.array, shape = (y, x) = (160, 120)
    :return: 
    """
    # 选择一个适当的范围，指定这两个点的邻域，比如半径为 10 像素
    # radius = 15

    # 确保 point1 和 point2 是整数元组
    point1 = tuple(map(int, point1))
    point2 = tuple(map(int, point2))

    x_min = min(point1[0], point2[0]) - 5
    y_min = min(point1[1], point2[1]) - 8
    x_max = max(point1[0], point2[0]) + 5
    y_max = max(point1[1], point2[1]) + 5

    # 计算 bounding box 的位置和大小
    bounding_box = {
        "top_left": (x_min, y_min),
        "bottom_right": (x_max, y_max),
        "width": x_max - x_min,
        "height": y_max - y_min
    }
    x, y, w, h = x_min, y_min, x_max - x_min, y_max - y_min
    
    return x_min, x_max, y_min, y_max


def compute_point_with_min_distance(point, points):
    """
    :param point: np.array, shape = (3,)
    :param points: np.array, shape = (x, y, 3)
    :return: 
    """
    distances = np.linalg.norm(points - point, axis=2)
    min_idx = np.unravel_index(np.argmin(distances), distances.shape)
    return min_idx


def compute_pressure_pos(pressure, smpl, file_path, save_fig=False):
    """
    :param pressure: np.array, shape = (num_frame, y, x) = (num_frame, 160, 120)
    :param smpl: smplx model
    """
    # print("Pressure shape:", pressure.shape)  # >>> Pressure shape: (17604, 160, 120)
    scale = 2.0/pressure.shape[1]
    carpet_pos = np.zeros((pressure.shape[2], pressure.shape[1], 3))
    for i in range(pressure.shape[2]):
        for j in range(pressure.shape[1]):
            carpet_pos[i, j, 0] = i*scale + 0.5*scale
            carpet_pos[i, j, 1] = -j*scale - 0.5*scale
            carpet_pos[i, j, 2] = 0.
    # print("Carpet pos shape:", carpet_pos.shape)  # >>> Carpet pos shape: (120, 160, 3)
    
    lankle = 7
    rankle = 8
    lfoot = 10
    rfoot = 11  # lankle = SMPL_joint_set.joint_names.index("left_ankle")
    joint_pos = smpl.joints[:, :24, :].cpu().numpy()
    # print("Joint pos shape:", joint_pos.shape)
    
    num_contact = [len(np.nonzero(pressure[f, :, :])[0]) for f in range(pressure.shape[0])]
    max_contact = max(num_contact)
    # print("Max contact:", max_contact)
    
    pressure_processed = []
    contact_sum = []
    pressure_fig = []
    
    for f in range(pressure.shape[0]):
        """
        joint pos and carpet pos are in the same coordinate system
        pressure array is in the different coordinate system
        """
        pressure_ = pressure[f, :, :]
        
        # do flip to make the image in the right direction
        pressure_ = cv2.flip(pressure_, 1)
        pressure_ = cv2.flip(pressure_, 0)
        
        joint_pos_ = joint_pos[f, :, :]
        
        la_contact_idx = compute_point_with_min_distance(joint_pos_[lankle, :], carpet_pos)
        ra_contact_idx = compute_point_with_min_distance(joint_pos_[rankle, :], carpet_pos)
        lf_contact_idx = compute_point_with_min_distance(joint_pos_[lfoot, :], carpet_pos)
        rf_contact_idx = compute_point_with_min_distance(joint_pos_[rfoot, :], carpet_pos)
        
        # print("\nFrame:", f, "LA:", la_contact_idx, "LF:", lf_contact_idx, "RA:", ra_contact_idx, "RF:", rf_contact_idx, "Num of Contact:", num_contact[f])
        
        lxmin, lxmax, lymin, lymax = compute_contact_region(la_contact_idx, lf_contact_idx)
        rxmin, rxmax, rymin, rymax = compute_contact_region(ra_contact_idx, rf_contact_idx)
        # print("LA Pressure:", pressure_[la_contact_idx[1], la_contact_idx[0]], ", LF Pressure:", pressure_[lf_contact_idx[1], lf_contact_idx[0]], ", RA Pressure:", pressure_[ra_contact_idx[1], ra_contact_idx[0]], ", RF Pressure:", pressure_[rf_contact_idx[1], rf_contact_idx[0]])
        
        # 创建一个彩色图像用于绘制左右脚的 bounding box
        img = cv2.cvtColor(pressure_, cv2.COLOR_GRAY2BGR)
        # img = cv2.normalize(img, None, 100, 255, cv2.NORM_MINMAX)  # 调整亮度，使背景更亮
        # 标记左右脚的接触点
        img[la_contact_idx[1], la_contact_idx[0]] = [0, 0, 255]
        img[ra_contact_idx[1], ra_contact_idx[0]] = [0, 0, 255]
        img[lf_contact_idx[1], lf_contact_idx[0]] = [0, 0, 255]
        img[rf_contact_idx[1], rf_contact_idx[0]] = [0, 0, 255]
        cv2.rectangle(img, (lxmin, lymin), (lxmax, lymax), (0, 255, 0), 2)  # 用绿色框表示左脚
        cv2.rectangle(img, (rxmin, rymin), (rxmax, rymax), (0, 0, 255), 2)  # 用红色框表示右脚
        # print("LA Pressure:", img[la_contact_idx[1], la_contact_idx[0]], ", LF Pressure:", img[lf_contact_idx[1], lf_contact_idx[0]], ", RA Pressure:", img[ra_contact_idx[1], ra_contact_idx[0]], ", RF Pressure:", img[rf_contact_idx[1], rf_contact_idx[0]])
        
        # 用白色矩形框在原图上标记绘制bounding box
        # cv2.rectangle(pressure_, (lxmin, lymin), (lxmax, lymax), (255, 255, 255), 2)  # 白色矩形框
        # cv2.rectangle(pressure_, (rxmin, rymin), (rxmax, rymax), (255, 255, 255), 2)  # 白色矩形框
        if save_fig:
            save_figure(f, img, file_path)
        
        # 计算接触区域内的像素之和
        lpressure = pressure_[lymin:lymax, lxmin:lxmax]  # 左脚图像
        rpressure = pressure_[rymin:rymax, rxmin:rxmax]  # 右脚图像
        # print("Frame:", f, "lpressure shape:", lpressure.shape, ", rpressure shape:", rpressure.shape)
        
        # if save_fig:
        #     visualize_pressure_regions(f, lpressure, rpressure, file_path)
        
        lcontact_sum = np.sum(lpressure)
        rcontact_sum = np.sum(rpressure)
        # print("Frame:", f, "LA Contact Sum:", lcontact_sum, ", RA Contact Sum:", rcontact_sum)
        
        pressure_processed.append(pressure_)
        
        if lcontact_sum == 0 and rcontact_sum == 0:
            contact_sum.append([lcontact_sum, rcontact_sum])
            pressure_fig.append([lpressure, rpressure])
            # print("Frame", f, ": No contact! Use preset pressure!","LA Contact Sum:", lcontact_sum, ", RA Contact Sum:", rcontact_sum, "lpressure shape:", lpressure.shape, ", rpressure shape:", rpressure.shape)

        else:
            contact_sum.append([lcontact_sum, rcontact_sum])
            pressure_fig.append([lpressure, rpressure])
    
    pressure_processed = np.array(pressure_processed)
    contact_sum = torch.tensor(contact_sum, dtype=torch.float32)
    # y_set = np.array([[pressure_single[f][0][0],  pressure_single[f][1][0]] for f in range(len(pressure_single))])
    # x_set = np.array([[pressure_single[f][0][1],  pressure_single[f][1][1]] for f in range(len(pressure_single))])
    
    return pressure_processed, contact_sum, pressure_fig


def compute_smpl_com(smpl, betas, body_pose, global_orient, transl, batch_size=5000):
    print('compute_smpl_com ...')
    num_frame = body_pose.shape[0]
    start = [i*batch_size for i in range(num_frame//batch_size + 1)]
    end = [(i+1)*batch_size for i in range(num_frame//batch_size)]
    end.append(num_frame)
    com_ = torch.Tensor([]).to(transl.device)
    print('   num_frame = ', num_frame, 'start =', start, 'end =', end)
    for i, s in enumerate(start):
        e = end[i]
        print('   i =', i, 's =', s, 'e =', e)
        smpl_result = smpl(betas=betas[s:e, :], body_pose=body_pose[s:e, :], global_orient=global_orient[s:e, :], transl=transl[s:e, :])
        stability = StabilityMetrics(smpl.faces)
        com = stability.com_from_mesh(smpl_result.vertices)
        com = torch.cat((com_, com))
        com_ = com
        print("   frame {}  com: {}".format(i, com.shape))
    print('  com shape =', com.shape)
    return com


def compute_smpl_cop(smpl, betas, body_pose, global_orient, transl, batch_size=5000):
    print('compute_smpl_cop ...')
    num_frame = body_pose.shape[0]
    start = [i*batch_size for i in range(num_frame//batch_size + 1)]
    end = [(i+1)*batch_size for i in range(num_frame//batch_size)]
    end.append(num_frame)
    cop_ = torch.Tensor([]).to(transl.device)
    print('   num_frame = ', num_frame, 'start =', start, 'end =', end)
    for i, s in enumerate(start):
        e = end[i]
        print('   i =', i, 's =', s, 'e =', e)
        smpl_result = smpl(betas=betas[s:e, :], body_pose=body_pose[s:e, :], global_orient=global_orient[s:e, :], transl=transl[s:e, :])
        stability = StabilityMetrics(smpl.faces)
        cop = stability.cop_from_mesh(smpl_result.vertices)
        cop = torch.cat((cop_, cop))
        cop_ = cop
        print("   frame {}  cop: {}".format(i, cop.shape))
    print('  cop shape =', cop.shape)
    return cop


class DataLoader:
    def __init__(self, file_path, start_idx, end_idx=None, load_h2o_as_init=False):
        self.file_path = file_path
        print(f"Loading motionpro from: {self.file_path} from index {start_idx} to {end_idx}")
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print("Using device:", self.device)
        self.model_path = Paths.smpl_file_v10
        self.start = start_idx
        self.end = end_idx
        self.load_h2o_as_init = load_h2o_as_init
          
    def load_smpl_from_motionpro(self, file_name='smpl.npy', pkl_name=None):
        print("Loading smpl data ...")
        file_path = os.path.join(self.file_path, file_name)
        data = np.load(file_path, allow_pickle=True).item()
        
        if file_name == 'smpl.npy':
            pose_name = 'body_pose'
            beta_name = 'betas'
            orient_name = 'global_orient'
            transl_name = 'transl'
        elif file_name == 'pred_smpl.npy':
            pose_name = 'pred_pose'
            beta_name = 'pred_beta'
            orient_name = 'pred_orient'
            transl_name = 'pred_trans'
        
        if file_name == 'smpl.npy':
            self.body_pose = torch.Tensor(data[pose_name]).reshape(-1, 23, 3).to(self.device)  # >>> torch.Size([17442, 23, 3])
            self.num_frames = self.body_pose.shape[0]  # >>>  17442
            self.body_pose = torch.Tensor(data[pose_name]).reshape(-1, 23, 3).to(self.device)[self.start:self.end]
            self.betas = torch.Tensor(data[beta_name]).expand(self.num_frames, -1).to(self.device)[self.start:self.end]  # >>> torch.Size([17442, 10])
            self.orient = torch.Tensor(data[orient_name]).unsqueeze(1).to(self.device)[self.start:self.end]  # >>>  torch.Size([17442, 1, 3])
            self.transl = torch.Tensor(data[transl_name]).to(self.device)[self.start:self.end]  # >>>  torch.Size([17442, 3])
            self.smpl_create = smplx.create(model_type='smplx', model_path=self.model_path).to(self.device)

        elif file_name == 'pred_smpl.npy':
            print("smpl_data keys: {}".format(list(data.keys())))
            self.body_pose = torch.Tensor(data[pose_name]).to(self.device)
            self.num_frames = self.body_pose.shape[0]
            self.body_pose = torch.Tensor(data[pose_name]).to(self.device)[self.start:self.end]
            self.betas = torch.Tensor(data[beta_name]).to(self.device)[self.start:self.end]
            self.orient = torch.Tensor(data[orient_name]).to(self.device)[self.start:self.end]
            self.transl = torch.Tensor(data[transl_name]).to(self.device)[self.start:self.end]
            self.smpl_create = smplx.create(model_type='smplx', model_path=self.model_path).to(self.device)

        poses = torch.cat((self.orient, self.body_pose), dim=1)  # >>> torch.Size([17442, 24, 3])
        joint_matrix_local = art.math.axis_angle_to_rotation_matrix(poses.reshape(-1, 3)).reshape(-1, 24, 3, 3)
        self.joint_euler_local = art.math.rotation_matrix_to_euler_angle(joint_matrix_local.reshape(-1, 3, 3)).reshape(-1, 24, 3)
        self.orient_matrix = art.math.axis_angle_to_rotation_matrix(self.orient.reshape(-1, 3)).reshape(-1, 3, 3)
        
        if self.load_h2o_as_init:
            print(f"Loading initial joint angles from {os.path.join(self.file_path, pkl_name)}")
            pkl_data = joblib.load(os.path.join(self.file_path, pkl_name))
            key = list(pkl_data.keys())[0]
            self.root_trans_offset = pkl_data[key]['root_trans_offset']
            self.pose_aa = pkl_data[key]['pose_aa']
            self.dof = pkl_data[key]['dof']
            self.root_rot = pkl_data[key]['root_rot']
            self.fps = pkl_data[key]['fps']
            
            self.init_q = self.dof
        else:
            self.fps = 30
            self.init_q = np.zeros((self.num_frames, 23))[self.start:self.end]

    def load_smpl_from_tmm100(self, file_name, pkl_name=None):
        print("Loading SMPL data from TMM100 ...")
        with open(os.path.join(self.file_path, Paths.tmm100_filename, file_name), 'rb') as file:
            data = pickle.load(file)
        pose =  data['fullpose'].reshape(-1, 55, 3)[:, :24, :]  # (17701, 24, 3)
        transl = data['trans']
        betas = data['betas']
        self.num_frames = pose.shape[0]
        self.betas = torch.Tensor(betas[:10]).expand(pose.shape[0], -1).to(self.device)[self.start:self.end]
        self.transl = torch.Tensor(transl).to(self.device)[self.start:self.end]
        self.body_pose = torch.Tensor(pose[:, 1:, :]).to(self.device)[self.start:self.end]
        self.orient = torch.Tensor(pose[:, [0], :]).to(self.device)[self.start:self.end]
        self.smpl_create = smplx.create(model_type='smplx', model_path=self.model_path).to(self.device)
        
        poses = torch.cat((self.orient, self.body_pose), dim=1)  # >>> torch.Size([17442, 24, 3])
        joint_matrix_local = art.math.axis_angle_to_rotation_matrix(poses.reshape(-1, 3)).reshape(-1, 24, 3, 3)
        self.joint_euler_local = art.math.rotation_matrix_to_euler_angle(joint_matrix_local.reshape(-1, 3, 3)).reshape(-1, 24, 3)
        self.orient_matrix = art.math.axis_angle_to_rotation_matrix(self.orient.reshape(-1, 3)).reshape(-1, 3, 3)
        
        if self.load_h2o_as_init:
            print(f"Loading initial joint angles from {os.path.join(self.file_path, Paths.tmm100_filename, pkl_name)}")
            pkl_data = joblib.load(os.path.join(self.file_path, Paths.tmm100_filename, pkl_name))
            key = list(pkl_data.keys())[0]
            self.root_trans_offset = pkl_data[key]['root_trans_offset']
            self.pose_aa = pkl_data[key]['pose_aa']
            self.dof = pkl_data[key]['dof']
            self.root_rot = pkl_data[key]['root_rot']
            self.fps = pkl_data[key]['fps']
            
            self.init_q = self.dof
        else:
            self.fps = 50
            self.init_q = np.zeros((self.num_frames, 23))[self.start:self.end]

    def load_pressure_from_motionpro(self, file_name, save_pressure_fig=False):
        print("Loading pressure ...")
        file_path = os.path.join(self.file_path, file_name)
        pressure = np.load(file_path)["pressure"][self.start:self.end]
        self.smpl_model = self.smpl_create(betas=self.betas, body_pose=self.body_pose, global_orient=self.orient, transl=self.transl)
        _, self.foot_pressure_sum, self.foot_pressure_fig = compute_pressure_pos(pressure, self.smpl_model, self.file_path, save_fig=save_pressure_fig)
        print("foot_pressure_sum shape =", self.foot_pressure_sum.shape)  # torch.Size([18036, 2])
        self.foot_pressure_sum = self.foot_pressure_sum.to(self.device)
        pressure_LFoot = self.foot_pressure_sum[:, 0]
        pressure_RFoot = self.foot_pressure_sum[:, 1]
        self.pressure_offset = (pressure_RFoot + 2e-6) / (pressure_LFoot + pressure_RFoot + 1e-6)  # shape = (torch.Size([17442])
        # self.pressure_offset = torch.clamp(self.pressure_offset, 0.0, 2.0)
    
    def load_pressure_from_tmm100(self, file_name, save_pressure_fig=False):
        file_path = os.path.join(Paths.tmm100_root, Paths.tmm100_pressure, file_name)
        pressure = list(torch.load(file_path, weights_only=True).values())[0][0][self.start:self.end]  # 0(黑色/无压力),  255(白色/有压力)
        self.foot_pressure_fig = pressure.permute(0, 3, 1, 2)
        self.foot_pressure_sum = self.foot_pressure_fig.sum(dim=(2, 3)).to(self.device)
        pressure_LFoot = self.foot_pressure_sum[:, 0]
        pressure_RFoot = self.foot_pressure_sum[:, 1]
        self.pressure_offset = (pressure_RFoot + 2e-6) / (pressure_LFoot + pressure_RFoot + 1e-6)

    def compute_motion_inroot(self):
        parametric_model = art.ParametricModel(self.model_path)
        
        # load g1 shape betas
        self.betas, scale = joblib.load(Paths.smpl_file_g1)
        self.betas = self.betas.expand(self.num_frames, -1).to(self.device)[self.start:self.end]
        self.smpl_model = self.smpl_create(betas=self.betas, body_pose=self.body_pose, global_orient=self.orient, transl=self.transl)
        
        self.joint_position_global = self.smpl_model.joints[:, :24, :]  # torch.Size([17442, 45, 3]) --> torch.Size([17442, 24, 3])
        joint_axisangle_local = torch.cat((self.orient, self.body_pose), dim=1)  # >>> torch.Size([17442, 24, 3])
        joint_matrix_local = art.math.axis_angle_to_rotation_matrix(joint_axisangle_local.reshape(-1, 3)).reshape(-1, 24, 3, 3)  # torch.Size([17701, 24, 3, 3])
        root_inv_matrix = torch.linalg.pinv(joint_matrix_local[:, 0, :, :])  # torch.Size([17701, 3, 3])
        root_inv_matrix_exp = torch.unsqueeze(root_inv_matrix, dim=1).expand_as(joint_matrix_local)  # torch.Size([17701, 24, 3, 3])
        joint_position_relative = self.joint_position_global - self.joint_position_global[:, [0], :]  # torch.Size([17602, 24, 3])
        self.joint_position_inroot = torch.matmul(root_inv_matrix_exp, joint_position_relative.unsqueeze(-1)).squeeze(-1)  # global to root  # torch.Size([17602, 24, 3])
        self.joint_matrix_global = parametric_model.forward_kinematics(joint_matrix_local, self.betas, self.transl)[0]  # [batch_size, num_joint, 3, 3]
        self.joint_matrix_inroot = torch.matmul(root_inv_matrix_exp, self.joint_matrix_global)  # global to root
        
        # com =  compute_smpl_com(self.smpl_create, self.betas, self.body_pose, self.orient, self.transl)
        # com_position_relative = com - self.joint_position_global[:, 0, :]
        # self.com = torch.matmul(root_inv_matrix, com_position_relative.unsqueeze(-1)).squeeze(-1)  # torch.Size([17602, 3])  # global to root
        
        # lankle = self.joint_position_inroot[:, 7]  # shape: torch.Size([17602, 3])
        # rankle = self.joint_position_inroot[:, 8]  # shape: torch.Size([17602, 3])
        # # 计算com_offset, shape应该为torch.Size([17602])
        # # 对于批量数据，使用元素级乘法然后求和
        # com_diff = self.com - lankle  # (17602, 3)
        # ankle_diff = rankle - lankle  # (17602, 3)
        # # 点乘: 对每一帧计算 (com-lankle) · (rankle-lankle)
        # numerator = torch.sum(com_diff * ankle_diff, dim=1)  # (17602,)
        # denominator = torch.sum(ankle_diff * ankle_diff, dim=1)  # (17602,)
        # self.com_offset = numerator / denominator  # (17602,)
        
        # cop = compute_smpl_cop(self.smpl_create, self.betas, self.body_pose, self.orient, self.transl)
        # cop_position_relative = cop - self.joint_position_global[:, 0, :]
        # self.cop = torch.matmul(root_inv_matrix, cop_position_relative.unsqueeze(-1)).squeeze(-1)  # torch.Size([17602, 3])  # global to root

    def get_data_processed(self):
        self.data_processed = {
        'euler_poses': self.joint_euler_local,
        'transl': self.transl, 
        'orient': self.orient, 
        'orient_matrix': self.orient_matrix,
        'joint_matrix_inroot': self.joint_matrix_inroot, 
        'joint_matrix_global': self.joint_matrix_global, 
        'joint_position_inroot': self.joint_position_inroot, 
        'joint_position_global': self.joint_position_global, 
        'pressure_offset': self.pressure_offset, 
        'init_q': self.init_q,
        }
    
    def __getitem__(self, idx):
        return {key: value[idx] for key, value in self.data_processed.items()}
    
    def __len__(self):
        return self.data_processed['joint_position_inroot'].shape[0]


    def transform_to_g1(self):
        tho_h = self.joint_position_global[:, 0, :].reshape(-1, 3).to(self.device)
        Rho_h = art.math.axis_angle_to_rotation_matrix(self.orient.reshape(-1, 3)).reshape(-1, 3, 3).to(self.device)
        Tho_h = get_transformation_matrix(Rho_h, tho_h, device=self.device)
        
        Rro_ho = rotation_matrix('z', torch.pi/2) @  rotation_matrix('y', 0.)
        Rro_ho = Rro_ho.to(self.device)  # (3, 3)
        tro_ho = torch.tensor([0., 0., -0.0]).to(self.device)
        Tro_ho = get_transformation_matrix(Rro_ho, tro_ho, device=self.device)
        
        Rh_r = rotation_matrix('z', -torch.pi/2) @ rotation_matrix('y', -torch.pi/2) @ rotation_matrix('x', 0.)
        Rh_r = Rh_r.to(self.device)  # (3, 3)
        th_r = torch.tensor([0., 0., 0.]).to(self.device)
        Th_r = get_transformation_matrix(Rh_r, th_r, device=self.device)
        
        Tro_r = Tro_ho @ Tho_h @ Th_r
        
        Rro_r = Tro_r[:, :3, :3]
        tro_r = Tro_r[:, :3, 3]
        
        Rr_h = torch.linalg.pinv(Rh_r)  # (3, 3)
        self.joint_position_inroot = torch.matmul(Rr_h, self.joint_position_inroot.unsqueeze(-1)).squeeze(-1)
        self.joint_matrix_inroot = torch.matmul(Rr_h.unsqueeze(0), self.joint_matrix_inroot)
        
        self.joint_matrix_global = torch.matmul(Rro_r.unsqueeze(1), self.joint_matrix_inroot)
        self.joint_position_global = torch.matmul(Rro_r.unsqueeze(1), self.joint_position_inroot.unsqueeze(-1)).squeeze(-1) + tro_r.unsqueeze(1)
        
        self.global_quat = rotation_matrix_to_quaternion(Rro_r.reshape(-1, 3, 3)).reshape(-1, 1, 4)
        self.transl = tro_r
        self.orient = art.math.rotation_matrix_to_axis_angle(Rro_r.reshape(-1, 3, 3)).reshape(-1, 1, 3)
        self.orient_matrix = Rro_r

def smpl_pose_to_g1_q(poses, offset=False):
    """
    :param pose: SMPL pose tensor of shape (batch_size, 24, 3)
    :return: g1 joint dof tensor of shape (batch_size, 29)
    
    g1 joint dof:
    0left_hip_pitch_joint, 1left_hip_roll_joint, 2left_hip_yaw_joint, 3left_knee_joint, 4left_ankle_pitch_joint, 5left_ankle_roll_joint,
    6right_hip_pitch_joint, 7right_hip_roll_joint, 8right_hip_yaw_joint, 9right_knee_joint, 10right_ankle_pitch_joint, 11right_ankle_roll_joint,
    12waist_yaw_joint, 13waist_roll_joint, 14waist_pitch_joint,
    15left_shoulder_pitch_joint, 16left_shoulder_roll_joint, 17left_shoulder_yaw_joint, 18left_elbow_joint, 19left_wrist_roll_joint, 20left_wrist_pitch_joint, 21left_wrist_yaw_joint,
    22right_shoulder_pitch_joint, 23right_shoulder_roll_joint, 24right_shoulder_yaw_joint, 25right_elbow_joint, 26right_wrist_roll_joint, 27right_wrist_pitch_joint, 28right_wrist_yaw_joint,
    """
    batch_size = poses.shape[0]
    global_orient = poses[:, 0, :]
    body_pose = poses[:, 1:, :].reshape(batch_size, -1)
    idx_smpl2g1 = [
        0, 2, 1, 9, 18, 20,
        3, 5, 4, 12, 21, 23,
        7, 8, 6,
        45, 47, 46, 52, 57, 58, 59,
        48, 50, 49, 55, 60, 61, 62,
    ]
    if offset:
        # body_pose[:, 0] = body_pose[:, 0] - 0.1  # left_hip_pitch_joint
        # body_pose[:, 9] = body_pose[:, 9] + 0.3  # left_knee_joint
        # body_pose[:, 18] = body_pose[:, 18] - 0.2  # left_ankle_pitch_joint
        # body_pose[:, 3] = body_pose[:, 3] - 0.1  # right_hip_pitch_joint
        # body_pose[:, 12] = body_pose[:, 12] + 0.3  # right_knee_joint
        # body_pose[:, 21] = body_pose[:, 21] - 0.2   # right_ankle_pitch_joint
        
        body_pose[:, 47] = body_pose[:, 47] + np.pi/180*90  # left_shoulder_roll_joint
        body_pose[:, 52] = body_pose[:, 52] + np.pi/2  # left_elbow_joint
        body_pose[:, 50] = body_pose[:, 50] - np.pi/180*90  # right_shoulder_roll_joint
        body_pose[:, 55] = - body_pose[:, 55] + np.pi/2   # right_elbow_joint
        
        body_pose[:, 60] = - body_pose[:, 60]  # right_wrist_roll_joint
        body_pose[:, 61] = - body_pose[:, 61]  # right_wrist_pitch_joint
        
    # print('left elbow: {}; right elbow: {}'.format(body_pose[:, 52], body_pose[:, 55]))
    # pose_ =  np.concatenate([global_orient.reshape(batch_size, 1, 3), body_pose.reshape(batch_size, -1, 3)], axis=1)
    dof = body_pose[:, idx_smpl2g1]
    return dof


if __name__ == "__main__":
    # Example usage of processing pressure data
    file_path = "data/data/MotionPRO/MotionPRO_example/csy/2024-07-29-09-58-38"
    motionpro = DataLoader(file_path=file_path, start_idx=0, end_idx=None, load_h2o_as_init=False)
    motionpro.load_smpl_from_motionpro(file_name='smpl.npy')
    motionpro.load_pressure_from_motionpro(file_name='pressure.npz', save_pressure_fig=False)
    pressure_offset = motionpro.pressure_offset
    print("Pressure offset shape:", pressure_offset.shape)  # Should print the shape of pressure_offset
    
    # Example usage of processing TMM100 data
    # file_path = Paths.tmm100_root
    # tmm100 = DataLoader(file_path=file_path, start_idx=900, end_idx=None, load_h2o_as_init=False)
    # tmm100.load_smpl_from_tmm100(file_name='MOCAP_MRK_1_stageii.pkl')
    # tmm100.load_pressure_from_tmm100(file_name='Pressure_1.pt', save_pressure_fig=False)
    # pressure_offset = tmm100.pressure_offset
    # print("Pressure offset shape:", pressure_offset.shape)
