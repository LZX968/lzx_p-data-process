from dataset import DataLoader, smpl_pose_to_g1_q
import time
import numpy as np
from motionlib import *
from config import SMPL_joint_set
from scipy.optimize import minimize
import lib.articulate as art
import joblib


def motion_infer_bypress(offset, support):
    print("press offset:", offset)
    if support == contact_type.LeftSupport:  # 左腿支撑  offset=0
        if offset >= 2:  # 腾空
            switch = motion_type.LeftToNone
            support = contact_type.NoneSupport
        else:
            if offset > 0.05:
                switch = motion_type.LeftToDouble  # 左腿to双腿
                support = contact_type.DoubleSupport
            else:
                switch = motion_type.Stay  # 保持原状
            
    elif support == contact_type.RightSupport:  # 右腿支撑  offset=1
        if offset >= 2:  # 腾空
            switch = motion_type.RightToNone
            support = contact_type.NoneSupport
        else:
            if offset < 0.95: 
                switch = motion_type.RightToDouble  # 右腿to双腿
                support = contact_type.DoubleSupport  
            else:
                switch = motion_type.Stay  # 保持原状
            
    elif support == contact_type.DoubleSupport:  #  双腿支撑
        if offset >= 2:  # 腾空
            switch = motion_type.DoubleToNone
            support = contact_type.NoneSupport
        else:
            if offset <= 0.05:  # 双腿 to 左腿
                switch = motion_type.DoubleToLeft
                support = contact_type.LeftSupport
            elif offset >= 0.95:  # 双腿 to 右腿
                switch = motion_type.DoubleToRight
                support = contact_type.RightSupport
            else:  # 双腿支撑
                switch = motion_type.Stay
            
    elif support == contact_type.NoneSupport:  # 腾空
        if offset >= 2:  # 腾空
            switch = motion_type.Stay
        else:
            if offset <= 0.05:  # 腾空 to 左腿
                switch = motion_type.NoneToLeft
                support = contact_type.LeftSupport
            elif offset >= 0.95:  # 腾空 to 右腿
                switch = motion_type.NoneToRight
                support = contact_type.RightSupport
            else:  # 腾空 to 双腿
                switch = motion_type.NoneToDouble
                support = contact_type.DoubleSupport
    else:
        print('Warning: Unkown Support Type!')
            
    return switch, support


def print_support(support):
    if support == contact_type.LeftSupport:
        print("Left Support")
    elif support == contact_type.RightSupport:
        print('Right Support')
    elif support == contact_type.DoubleSupport:
        print('Double Support')
    elif support == contact_type.NoneSupport:
        print('None Support')
    else:
        print('Warning: Unkown Support Type!')


class InverseKinematicsOptimizer:
    def __init__(self, target_pos, target_mat, target_orient, target_transl, robot_model, target_offset, support, ref=None, q=None):
        self.target_pos = target_pos.detach().cpu().numpy()
        self.target_mat = target_mat.detach().cpu().numpy()
        self.target_orient = target_orient.detach().cpu().numpy()
        self.target_transl = target_transl.detach().cpu().numpy()
        self.robot_model = robot_model
        self.target_offset = target_offset
        self.support = support
        self.ref = ref
        if q is None:
            print("Using zero-joint-position as initial guess.")
            self.q = np.zeros(self.robot_model.nq)
        else:
            self.q = q
        self.lowerPositionLimit = robot_model.model.lowerPositionLimit
        self.upperPositionLimit = robot_model.model.upperPositionLimit
        self.upper_joint_name = G1_joint_set.upper_joint_pos
        self.lower_joint_name = G1_joint_set.lower_joint_pos
        self.upper_mat_name = G1_joint_set.upper_joint_mat
        self.Iz = np.array([0., 0., 1.])
        self.foot_dy = 0.18
        # print("lower limit:", self.lowerPositionLimit)
        # print("upper limit:", self.upperPositionLimit)

    def bnds(self):
        bnds = [(self.lowerPositionLimit[i], self.upperPositionLimit[i]) for i in range(self.lowerPositionLimit.shape[0])]
        return bnds
    
    def _q_err(self, x):
        return np.linalg.norm(x - self.q)**2

    def _joint_pos_err(self, x):
        w1 = 100.
        w2 = 100.
        
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()

        upper_pos_cur = self.robot_model.get_frame_positions(self.upper_joint_name, target_frame_name='universe')
        upper_pos_err = np.linalg.norm(upper_pos_cur - self.target_pos[SMPL_joint_set.upper_pos_idx, :].reshape(-1))**2

        lower_pos_cur = self.robot_model.get_frame_positions(self.lower_joint_name, target_frame_name='universe')
        lower_pos_err = np.linalg.norm(lower_pos_cur - self.target_pos[SMPL_joint_set.lower_pos_idx, :].reshape(-1))**2

        return w1 * upper_pos_err + w2 * lower_pos_err

    def _joint_mat_err(self, x):
        w = 1.
        
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()
        
        upper_mat_cur = self.robot_model.get_frame_orientations(self.upper_mat_name, target_frame_name='universe')
        upper_mat_err = np.linalg.norm(compute_mat_err(upper_mat_cur, self.target_mat[SMPL_joint_set.upper_mat_idx, :, :]))**2
        
        return w * upper_mat_err

    def _offset_err(self, x):
        wo = 1.
        wf = 1.
        
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()

        com = self.robot_model.cal_com_position(x, 'universe')
        pos_lfoot = self.robot_model.get_frame_positions(['left_ankle_roll_joint'], target_frame_name='universe')[0]
        pos_rfoot = self.robot_model.get_frame_positions(['right_ankle_roll_joint'], target_frame_name='universe')[0]
        offset = compute_com_offset(com, pos_lfoot, pos_rfoot, self.support)
        offset_err = (offset - self.target_offset) ** 2
        offset_err = compute_err_in_support(offset_err, self.support)
        

        normal = com - (pos_lfoot + offset * (pos_rfoot - pos_lfoot))
        mat_foot = compute_mat_from_normal(normal, np.array([0., 0., 1.]))
        mat_lfoot = self.robot_model.get_frame_orientations(['left_ankle_roll_joint'], target_frame_name='universe').unsqueeze(0)
        mat_rfoot = self.robot_model.get_frame_orientations(['right_ankle_roll_joint'], target_frame_name='universe').unsqueeze(0)
        mat_lfoot_err = np.linalg.norm(compute_mat_err(mat_lfoot, mat_foot))**2
        mat_rfoot_err = np.linalg.norm(compute_mat_err(mat_rfoot, mat_foot))**2
        mat_feet_err = mat_lfoot_err + mat_rfoot_err
        
        return wo * offset_err + wf * mat_feet_err
    
    def _orient_err(self, x):
        w = 1.
        
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()
        
        if self.support == contact_type.RightSupport:
            frame = 'right_ankle_roll_joint'
        else:
            frame = 'left_ankle_roll_joint'
        orient = self.robot_model.get_frame_orientations(['universe'], target_frame_name=frame)
        orient_err = np.linalg.norm(compute_mat_err(orient, self.target_orient))**2
        
        return w * orient_err

    def _feet_err(self, x):
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()
        if self.support == contact_type.RightSupport:
            feet_err = self.robot_model.cal_frame_transform('left_ankle_roll_link', 'right_ankle_roll_link')
        elif self.support == contact_type.LeftSupport:
            feet_err = self.robot_model.cal_frame_transform('right_ankle_roll_link', 'left_ankle_roll_link')
        elif self.support == contact_type.DoubleSupport:
            feet_err = self.robot_model.cal_frame_transform('right_ankle_roll_link', 'left_ankle_roll_link')
        else:
            feet_err = self.robot_model.cal_frame_transform('left_ankle_roll_link', 'left_ankle_roll_link')
        rotation_err = feet_err.rotation
        translation_err = feet_err.translation
        ztrans_err = translation_err[2]
        ytrans_err = np.linalg.norm(translation_err[1]) - self.foot_dy * np.exp(-np.abs(ztrans_err) / 0.5)
        Iz_ = np.dot(rotation_err, self.Iz)
        cos = np.dot(Iz_, self.Iz) / np.linalg.norm(Iz_)
        rot_err = 1. - cos
        return rot_err, ztrans_err, ytrans_err

    def loss_function(self, x):
        wq = 1.0
        wu = 10.
        # wu_mat = 0.
        wl = 5.
        w_offset = 10.
        wf = 10.
        w_orient = 0.01
        
        self.robot_model.forward_kinematics(x)
        self.robot_model.update_frame_placement()
        
        self.q_err = np.linalg.norm(x - self.q)**2
        
        pos_upper = self.robot_model.get_frame_positions(self.upper_joint_name, target_frame_name='universe')
        self.upper_pos_err = np.linalg.norm(pos_upper - self.target_pos[SMPL_joint_set.upper_pos_idx, :].reshape(-1))**2
        
        # mat_lwrist = self.robot_model.get_frame_orientations(["left_wrist_roll_link"], target_frame_name='universe').reshape(3, 3)
        # mat_rwrist = self.robot_model.get_frame_orientations(["right_wrist_roll_link"], target_frame_name='universe').reshape(3, 3)
        # target_mat_lwrist = self.target_mat[SMPL_joint_set.lwrist_idx, :, :].reshape(3, 3)
        # mat_lwrist_err = np.linalg.norm(compute_mat_err(mat_lwrist, target_mat_lwrist))**2
        # target_mat_rwrist = self.target_mat[SMPL_joint_set.rwrist_idx, :, :].reshape(3, 3) * rotation_matrix('z', np.pi).cpu().numpy()
        # mat_rwrist_err = np.linalg.norm(compute_mat_err(mat_rwrist, target_mat_rwrist))**2
        # self.upper_mat_err = mat_lwrist_err + mat_rwrist_err

        pos_lower = self.robot_model.get_frame_positions(self.lower_joint_name, target_frame_name='universe')
        self.lower_pos_err = np.linalg.norm(pos_lower - self.target_pos[SMPL_joint_set.lower_pos_idx, :].reshape(-1))**2

        com = self.robot_model.cal_com_position(x, 'universe')
        pos_lfoot = self.robot_model.get_frame_positions(['left_ankle_roll_link'], target_frame_name='universe')
        pos_rfoot = self.robot_model.get_frame_positions(['right_ankle_roll_link'], target_frame_name='universe')
        self.offset = compute_com_offset(com, pos_lfoot, pos_rfoot, self.support)
        offset_err = (self.offset - self.target_offset) ** 2
        self.offset_err = compute_err_in_support(offset_err, self.support)

        normal = com - (pos_lfoot + self.offset * (pos_rfoot - pos_lfoot))
        mat_foot_target = compute_mat_from_normal(normal, np.array([0., 0., 1.]))
        mat_lfoot_target = extract_z_rotation_matrix(self.target_mat[SMPL_joint_set.lankle_idx, :, :].reshape(3, 3)) @ mat_foot_target
        mat_rfoot_target = extract_z_rotation_matrix(self.target_mat[SMPL_joint_set.rankle_idx, :, :].reshape(3, 3)) @ mat_foot_target
        mat_lfoot = self.robot_model.get_frame_orientations(['left_ankle_roll_link'], target_frame_name='universe').reshape(3, 3)
        mat_rfoot = self.robot_model.get_frame_orientations(['right_ankle_roll_link'], target_frame_name='universe').reshape(3, 3)
        mat_lfoot_err = np.linalg.norm(compute_mat_err(mat_lfoot, mat_foot_target))**2
        mat_rfoot_err = np.linalg.norm(compute_mat_err(mat_rfoot, mat_foot_target))**2
        mat_feet_err = mat_lfoot_err + mat_rfoot_err
        self.mat_feet_err = compute_err_in_support(mat_feet_err, self.support)
        
        # if self.support == contact_type.RightSupport:
        #     feet_err = self.robot_model.cal_frame_transform('left_ankle_roll_link', 'right_ankle_roll_link')
        # elif self.support == contact_type.LeftSupport:
        #     feet_err = self.robot_model.cal_frame_transform('right_ankle_roll_link', 'left_ankle_roll_link')
        # elif self.support == contact_type.DoubleSupport:
        #     feet_err = self.robot_model.cal_frame_transform('right_ankle_roll_link', 'left_ankle_roll_link')
        # else:
        #     feet_err = self.robot_model.cal_frame_transform('left_ankle_roll_link', 'left_ankle_roll_link')
        # rotation_err = feet_err.rotation
        # translation_err = feet_err.translation
        # self.ytrans_err = self.foot_dy - np.linalg.norm(translation_err[1])
        # Iz_ = np.dot(rotation_err, self.Iz)
        # cos = np.dot(Iz_, self.Iz) / np.linalg.norm(Iz_)
        # self.rot_err = 1. - cos

        orient = self.robot_model.get_frame_orientations(['universe'], target_frame_name=self.ref).reshape(3, 3)
        orient_err = np.linalg.norm(compute_mat_err(orient, self.target_orient))**2
        self.orient_err = compute_err_in_support(orient_err, self.support)
        
        self.loss = wq * self.q_err + \
            wu * self.upper_pos_err + wl * self.lower_pos_err + \
            w_offset * self.offset_err + wf * self.mat_feet_err + \
            w_orient * self.orient_err

        return self.loss

    def scipy_optimize(self):
        cost = self.loss_function
        # ux0 = np.random.uniform(self.lowerPositionLimit[-8:], self.upperPositionLimit[-8:], 8)
        # lx0 = np.zeros(15)
        # x0 = np.concatenate([ux0, lx0])
        # x0 = np.zeros(self.robot_model.nq)
        # x0 = G1_joint_set.default_joint_pos
        x0 = self.q.copy()  # use the initial guess as the current q
        bnds = self.bnds()
        if self.support == contact_type.DoubleSupport:
            cons = (
            # {'type': 'eq',   'fun': lambda x: self._feet_err(x)[0]},
            {'type': 'eq',   'fun': lambda x: self._feet_err(x)[1]},
            {'type': 'ineq', 'fun': lambda x: self._feet_err(x)[2]},
            )
        elif self.support == contact_type.LeftSupport:
            cons = (
            # {'type': 'eq',   'fun': lambda x: self._feet_err(x)[0]},
            {'type': 'ineq', 'fun': lambda x: self._feet_err(x)[1]},
            {'type': 'ineq', 'fun': lambda x: self._feet_err(x)[2]},
            )
        elif self.support == contact_type.RightSupport:
            cons = (
            # {'type': 'eq',   'fun': lambda x: self._feet_err(x)[0]},
            {'type': 'ineq', 'fun': lambda x: self._feet_err(x)[1]},
            {'type': 'ineq', 'fun': lambda x: self._feet_err(x)[2]},
            )
        else:
            cons = None
        options = {
            'maxiter': 50000,        # 增加最大迭代次数
            'ftol': 1e-6,          # 放宽函数收敛容差
            'disp': True,
            'eps': 1e-8,           # 梯度计算步长
            'maxfun': 15000        # 增加最大函数评估次数
        }

        print('------------ minimize loss ------------')
        res = minimize(cost, x0, method='SLSQP', constraints=cons, bounds=bnds, options=options)

        print('q_err:', self.q_err)
        print('upper_pos_err:', self.upper_pos_err)
        print('lower_pos_err:', self.lower_pos_err)
        # print('upper_mat_err:', self.upper_mat_err)
        # print('offset:', self.offset)
        # print('target offset:', self.target_offset)
        print('offset_err:', self.offset_err)
        print('mat_feet_err:', self.mat_feet_err)
        print('orient_err:', self.orient_err)
        print('total err:', self.loss)

        if res.success:
            return res.x
        else:
            print("Optimization failed:", res.message)
            return None


class MotionRetarget:
        def __init__(self, file_path, pkl_filename, start_f, end_f, load_h2o):
            motion_data = DataLoader(file_path=file_path, start_idx=start_f, end_idx=end_f, load_h2o_as_init=load_h2o)
            self.motion_data = motion_data
            self.load_h2o_as_init = load_h2o
            self.device = self.motion_data.device
            
            self.motion_data.load_smpl_from_motionpro(file_name='smpl.npy', pkl_name=f'{pkl_filename}_{start_f}-{end_f}.pkl')
            self.motion_data.load_pressure_from_motionpro(file_name='pressure.npz')

            # self.motion_data.load_smpl_from_tmm100(file_name='MOCAP_MRK_1_stageii.pkl', pkl_name=f'{pkl_filename}_{start_f}-{end_f}.pkl')
            # self.motion_data.load_pressure_from_tmm100(file_name='Pressure_1.pt')
            
            self.motion_data.compute_motion_inroot()

            self.motion_data.transform_to_g1()
            self.motion_data.get_data_processed()

            self.start_frame = 0
            self.support = contact_type.DoubleSupport
            self.switch = motion_type.Stay
            self.pre_ref = None
            self.ref = 'right_ankle_roll_link'
            
            self.whole_frame = self.motion_data.__len__()
            
            self.robot_model = PinocchioModel(Paths.robot_model_file)
            self.scale = 0.8
            self.q = G1_joint_set.default_joint_pos
            self.prev_transl_target = None
            self.prev_transl = None

            self.h2o_data_dump = {}
            self.data_dump = {}
            self.root_trans_offset_dump = []
            self.pose_aa_g1_new_dump = []
            self.dof_pose_new_dump = []
            self.root_rot_dump = []
            self.pressure_offset_dump = []

            self.g1_rotation_axis = torch.tensor([[
                [0, 1, 0],  # l_hip_yaw
                [1, 0, 0],  # l_hip_roll
                [0, 0, 1],  # l_hip_pitch

                [0, 1, 0],  # l_kneel

                [0, 1, 0],  # l_ankle_pitch
                [1, 0, 0],  # l_ankle_roll

                [0, 1, 0],  # r_hip_yaw
                [1, 0, 0],  # r_hip_roll
                [0, 0, 1],  # r_hip_pitch

                [0, 1, 0],  # kneel

                [0, 1, 0],  # r_ankle_pitch
                [1, 0, 0],  # r_ankle_roll

                [0, 0, 1],  # waist_yaw
                [1, 0, 0],  # waist_roll
                [0, 1, 0],  # waist_pitch

                [0, 1, 0],  # l_shoulder_pitch
                [1, 0, 0],  # l_shoulder_roll
                [0, 0, 1],  # l_shoulder_yaw

                [0, 1, 0],  # l_elbow

                [0, 1, 0],  # r_shoulder_pitch
                [1, 0, 0],  # r_shoulder_roll
                [0, 0, 1],  # r_shoulder_yaw

                [0, 1, 0],  # r_elbow

            ]]).to(self.device)

        def update_contact_frame(self):
            self.pre_ref = self.ref
            if self.switch == motion_type.DoubleToLeft:
                self.ref = 'left_ankle_roll_link'
            elif self.switch == motion_type.DoubleToRight:
                self.ref = 'right_ankle_roll_link'
            elif self.switch == motion_type.LeftToDouble:
                self.ref = 'right_ankle_roll_link'
            elif self.switch == motion_type.RightToDouble:
                self.ref = 'left_ankle_roll_link'
            elif self.switch == motion_type.NoneToLeft:
                self.ref = 'left_ankle_roll_link'
            elif self.switch == motion_type.NoneToRight:
                self.ref = 'right_ankle_roll_link'
            # elif self.switch == motion_type.LeftToNone:
            #     self.ref = 'left_ankle_roll_link'
            # elif self.switch == motion_type.RightToNone:
            #     self.ref = 'right_ankle_roll_link'

            print('Reference frame from {} set to {}'.format(self.pre_ref, self.ref))

        def update_contact_state(self):
            # if self.switch == motion_type.DoubleToLeft or self.switch == motion_type.DoubleToRight or self.switch == motion_type.LeftToDouble or self.switch == motion_type.RightToDouble:
            #     print('update contact state')
            feet_orient_diff = self.robot_model.get_frame_orientations([self.ref], target_frame_name=self.pre_ref).reshape(3, 3)
            feet_transl_diff = self.robot_model.get_frame_positions([self.ref], target_frame_name=self.pre_ref).reshape(3)
            feet_transl_diff[2] = 0.0
            feet_orient_diff = extract_z_rotation_matrix(feet_orient_diff)  # Extract the rotation around Z-axis
            # else:
            #     feet_orient_diff = np.eye(3)
            #     feet_transl_diff = np.zeros(3)
            #     pass  # TODO: handle other cases
            
            self.contact_orient = self.contact_orient @ feet_orient_diff
            self.contact_transl = self.contact_transl + feet_transl_diff

        def main(self, output_path):
            i = self.start_frame
            try:
                begin_time = time.time()
                while True:
                        if i >= self.whole_frame:
                            break
                        print(f"----------------------------- Processing frame {i+1}/{self.whole_frame} -----------------------------")
                        target_motion = self.motion_data.__getitem__(i)
                        offset_target = target_motion['pressure_offset'].detach().cpu().item()
                        self.switch, self.support = motion_infer_bypress(offset_target, self.support)
                        print_support(self.support)
                        self.update_contact_frame()
                        mat_target = target_motion['joint_matrix_inroot']  # torch.Size([24, 3, 3])
                        pos_target = target_motion['joint_position_inroot']  # torch.Size([24, 3])
                        orient_target = target_motion['orient_matrix']  # torch.Size([3, 3])
                        transl_target = target_motion['transl']  # torch.Size([3])
                        poses = target_motion['euler_poses']  # torch.Size([24, 3])
                        init_q = target_motion['init_q']  # (23,)

                        # optimizer = InverseKinematicsOptimizer(pos_target, mat_target, orient_target, transl_target, self.robot_model, offset_target, self.support, self.ref, self.q)
                        # self.q = optimizer.scipy_optimize()
                        
                        # if i == self.start_frame:
                        #     self.prev_transl_target = transl_target.clone()
                        #     transl_target_scaled = transl_target.clone()
                        #     # self.q = smpl_pose_to_g1_q(poses.reshape(-1, 24, 3), offset=True)  # torch.Size([1, 29])
                        #     # self.q = self.q[:, G1_joint_set.idx_23dof].detach().cpu().numpy()
                            
                        #     # init state
                        #     self.robot_model.forward_kinematics(self.q)
                        #     self.robot_model.update_frame_placement()
                        #     if self.support == contact_type.NoneSupport:
                        #         pass  # TODO: handle NoneSupport case
                        #     else:
                        #         self.contact_orient, self.contact_transl = self.robot_model.get_frame_global_states([self.ref], orient_target.detach().cpu().numpy(), transl_target_scaled.detach().cpu().numpy())
                        #         self.contact_orient, self.contact_transl = self.contact_orient.reshape(3, 3), self.contact_transl.reshape(3)
                        #         orient_wrt_contact = self.robot_model.get_frame_orientations(['universe'], target_frame_name=self.ref)
                        #         self.contact_orient = extract_z_rotation_matrix(self.contact_orient) # @ orient_wrt_contact
                        #         self.contact_transl[2] = 0.04
                              
                        # self.robot_model.forward_kinematics(self.q)
                        # self.robot_model.update_frame_placement()
                        # self.update_contact_state()
                        # orient_wrt_contact = self.robot_model.get_frame_orientations(['universe'], target_frame_name=self.ref).reshape(3, 3)
                        # transl_wrt_contact = self.robot_model.get_frame_positions(['universe'], target_frame_name=self.ref).reshape(3)
                        # orient = self.contact_orient @ orient_wrt_contact
                        # # orient = extract_z_rotation_matrix(orient_target.detach().cpu().numpy()) @ orient
                        # transl = self.contact_transl + transl_wrt_contact
                        # orient, transl = torch.Tensor(orient).to(self.device), torch.Tensor(transl).to(self.device)

                        # # transl_target_scaled[:2] = (transl_target[:2] - self.prev_transl_target[:2]) * self.scale + transl_target_scaled[:2]  # torch.Size([3])
                        # # transl_target_scaled[2] = transl_target[2]
                        # # self.prev_transl_target = transl_target.clone()
                        
                        # # if i == self.start_frame:
                        # #     self.prev_transl = transl.clone()
                        # # transl[:2] = (transl[:2] - self.prev_transl[:2]) * self.scale + transl[:2]  # torch.Size([3])
                        # # transl[2] = transl[2]
                        # # self.prev_transl = transl.clone()
                        
                        # # save the data
                        # gt_root_rot = art.math.rotation_matrix_to_axis_angle(orient.reshape(-1, 3, 3))
                        # dof_pos_new = torch.tensor(self.q.copy()).to(self.device)  # torch.Size([23])
                        # self.dof_pose_new_dump.append(dof_pos_new)
                        
                        # self.root_trans_offset_dump.append(transl.clone())
                        
                        # pose_aa_g1_new = torch.cat([gt_root_rot.reshape(1, 1, 1, 3), self.g1_rotation_axis * dof_pos_new.reshape(1, 1, -1, 1), torch.zeros((1, 1, 3, 3)).to(self.device)], axis=2)
                        # self.pose_aa_g1_new_dump.append(pose_aa_g1_new.reshape(-1, 3))
                        
                        # gt_root_mat = art.math.axis_angle_to_rotation_matrix(gt_root_rot.reshape(-1, 3)).reshape(-1, 3, 3)
                        # self.root_rot_dump.append(rotation_matrix_to_quaternion(gt_root_mat).reshape(4))
                        
                        # self.pressure_offset_dump.append(offset_target)

                        i += 1

            # except Exception as e:
            #     print("Error during retargeting:", e)
            #     return None

            finally:
                # self.root_trans_offset_dump = torch.stack(self.root_trans_offset_dump).float()
                # # self.root_trans_offset_dump[:, 2] -= self.root_trans_offset_dump[:, 2].min().item() - 0.04
                # self.pose_aa_g1_new_dump = torch.stack(self.pose_aa_g1_new_dump).float()
                # self.dof_pose_new_dump = torch.stack(self.dof_pose_new_dump).float()
                # self.root_rot_dump = torch.stack(self.root_rot_dump).float()
                # self.pressure_offset_dump = torch.tensor(self.pressure_offset_dump).float().unsqueeze(1)

                # self.data_dump["smpl"] = {
                #     "root_trans_offset": self.root_trans_offset_dump.cpu().detach().numpy(),
                #     "pose_aa": self.pose_aa_g1_new_dump.cpu().detach().numpy(),
                #     "dof": self.dof_pose_new_dump.cpu().detach().numpy(),
                #     "root_rot": self.root_rot_dump.cpu().detach().numpy(),
                #     "fps": self.motion_data.fps,
                #     "pressure_offset": self.pressure_offset_dump.cpu().detach().numpy()
                # }
                # joblib.dump(self.data_dump, output_path)
                # print(f"Processed Data saved to {output_path}")
                if self.load_h2o_as_init:
                    self.h2o_data_dump['smpl'] = {
                        "root_trans_offset": self.motion_data.root_trans_offset,
                        "pose_aa": self.motion_data.pose_aa,
                        "dof": self.motion_data.dof,
                        "root_rot": self.motion_data.root_rot,
                        "fps": self.motion_data.fps,
                        "pressure_offset": self.motion_data.pressure_offset.unsqueeze(1)
                    }
                    joblib.dump(self.h2o_data_dump, output_path.replace('rgbp', 'h2o'))
                    print(f"Saving H2O data to {output_path.replace('rgbp', 'h2o')}")

                print(f"Frame {i} processed in {time.time() - begin_time:.4f} seconds")
                if i >= self.whole_frame:
                    print("Done.")
                else:
                    print(f'INFO: The program does not run to the end. ({i - self.start_frame}/{self.whole_frame - self.start_frame})')
                
                    
if __name__ == "__main__":
    start_f = 6530
    end_f = 6900
    load_h2o = True
    file_path = Paths.motionpro_root
    pkl_file_name = Paths.motionpro_filename
    motion_retarget = MotionRetarget(file_path, pkl_file_name, start_f, end_f, load_h2o)
    motion_retarget.main(output_path=os.path.join(Paths.motionpro_output, f"{pkl_file_name}_rgbp_{start_f}-{end_f}.pkl"))
    
    # start_f = 900
    # end_f = 5000
    # load_h2o = False
    # file_path = Paths.tmm100_root
    # pkl_file_name = 'Subject1_MOCAP_MRK_1_stageii'
    # motion_retarget = MotionRetarget(file_path, pkl_file_name, start_f, end_f, load_h2o)
    # motion_retarget.main(output_path=os.path.join(Paths.tmm100_output, f"{pkl_file_name}_rgbp_{start_f}-{end_f}.pkl"))