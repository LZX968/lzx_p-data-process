r"""
    Config for paths, joint set, and normalizing scales.
"""
from datetime import datetime
import numpy as np
import os


def get_current_time_formatted():
    current_time = datetime.now()
    time_str = current_time.strftime('%Y%m%d%H%M%S')
    return time_str

class Paths:
    data_path = '/media/louie/data/data_PIP'
    raw_amass_dir = data_path + '/dataset/AMASS'      # raw AMASS dataset path (raw_amass_dir/ACCAD/ACCAD/s001/*.npz)
    amass_dir = data_path + '/dataset_work/AMASS'         # output path for the synthetic AMASS dataset
    physics_model_file = data_path + '/models/urdfmodels/physics.urdf'      # physics body model path
    physicsmodified_model_file = data_path + '/models/urdfmodels/physics_modified.urdf'      # physics body model path

    smpl_file_v10 = '/home/lzx/project/motionpro_data/SMPL_python_v100/models/smpl_basicmodel_male.pkl'  # official SMPL model path  
    smpl_file_v11 = '/home/lzx/project/motionpro_data/human2humanoid-g1-main/data/smpl/SMPL_NEUTRAL.pkl'
    smpl_file_g1 = "/home/lzx/project/motionpro_data/human2humanoid-g1-main/data/g1/shape_optimized_asap.pkl"  

    robot_model_file = '/home/lzx/project/motionpro_data/human2humanoid-g1-main/resources/robots/G1/urdf/g1_29dof_anneal_23dof.urdf'
    
    motionpro_root = "/home/lzx/project/motionpro_data/Toy_Sequence/2024-07-29-09-58-38"
    motionpro_filename = "toy"
    motionpro_output = "data/data/MotionPRO/MotionPRO_Retargeted"
    
    tmm100_root = '/media/louie/data/Taiji/data_processed'
    tmm100_filename = 'smpl_gt/mosh_result/Subject1'
    tmm100_pressure = 'pressure/Subject1'
    tmm100_output = 'data/data/TMM100/TMM100_Retargeted'
    

class G1_joint_set:
    joint_names = [
        'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link',
        'left_ankle_pitch_link', 'left_ankle_roll_link',
        'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link',
        'right_ankle_pitch_link', 'right_ankle_roll_link',
        'waist_yaw_link', 'waist_roll_link', 'waist_pitch_link',
        'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 
        'left_wrist_roll_link', 'left_wrist_pitch_link', 'left_wrist_yaw_link',
        'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link', 
        'right_wrist_roll_link', 'right_wrist_pitch_link', 'right_wrist_yaw_link',
    ]
    upper_joint_pos = [
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"
    ]
    lower_joint_pos = [
        'left_hip_pitch_link', 'left_knee_link', 'left_ankle_pitch_link',
        'right_hip_pitch_link', 'right_knee_link', 'right_ankle_pitch_link'
    ]
    upper_joint_mat = [
        "left_wrist_roll_link", "right_wrist_roll_link"
    ]
    idx_23dof = [
        0, 1, 2, 3, 
        4, 5, 
        6, 7, 8, 9, 
        10, 11, 
        12, 13, 14, 
        15, 16, 17, 18, 
        # 19, 20, 21, 
        22, 23, 24, 25,
        # 26, 27, 28
    ]
    default_joint_pos = np.array([
        -0.1, 0., 0., 0.3, -0.2, 0.,
        -0.1, 0., 0., 0.3, -0.2, 0.,
        0., 0., 0.,
        0., 0., 0., 0.,
        0., 0., 0., 0.
    ])
    default_joint_angles = { # = target angles [rad] when action = 0.0
            'left_hip_pitch_joint' : -0.1, 
            'left_hip_roll_joint' : 0., 
            'left_hip_yaw_joint' : 0., 
            'left_knee_joint' : 0.3,     
            'left_ankle_pitch_joint' : -0.2, 
            'left_ankle_roll_joint' : 0., 
            'right_hip_pitch_joint' : -0.1, 
            'right_hip_roll_joint' : 0., 
            'right_hip_yaw_joint' : 0., 
            'right_knee_joint' : 0.3, 
            'right_ankle_pitch_joint': -0.2, 
            'right_ankle_roll_joint' : 0, 
            'waist_yaw_joint' : 0., 
            'waist_roll_joint' : 0., 
            'waist_pitch_joint' : 0., 
            'left_shoulder_pitch_joint': 0.,
            'left_shoulder_roll_joint': 0., #3.14159/180*60,
            'left_shoulder_yaw_joint': 0.,
            'left_elbow_joint': 0., #3.14159/2,
            # 'left_wrist_roll_joint': 0., 
            # 'left_wrist_pitch_joint': 0., 
            # 'left_wrist_yaw_joint': 0., 
            'right_shoulder_pitch_joint': 0., 
            'right_shoulder_roll_joint': 0., #-3.14159/180*60,
            'right_shoulder_yaw_joint': 0.,
            'right_elbow_joint': 0., #3.14159/2,
            # 'right_wrist_roll_joint': 0.,
            # 'right_wrist_pitch_joint': 0.,
            # 'right_wrist_yaw_joint': 0.,
        }


class SMPL_joint_set:
    joint_names = [
    "pelvis",                   # 0 
    "left_hip",               # 1 (0,1,2)
    "right_hip",            # 2 (3,4,5)
    "spine1",                 # 3 (6,7,8)
    "left_knee",            # 4 (9,10,11)
    "right_knee",         # 5 (12,13,14)
    "spine2",                  # 6 (15,16,17)
    "left_ankle",          # 7 (18,19,20)
    "right_ankle",        # 8 (21,22,23) 
    "spine3",                 # 9 (24,25,26)
    "left_foot",             # 10 (27,28,29)
    "right_foot",          # 11 (30,31,32)
    "neck",                     # 12 (33,34,35)
    "left_collar",          # 13 (36,37,38)
    "right_collar",       # 14 (39,40,41)
    "head",                     # 15 (42,43,44)
    "left_shoulder",    # 16 (45,46,47)
    "right_shoulder", # 17 (48,49,50)
    "left_elbow",          # 18 (51,52,53)
    "right_elbow",       # 19 (54,55,56)
    "left_wrist",            # 20 (57,58,59)
    "right_wrist",         # 21 (60,61,62)
    "left_hand",           # 22 (63,64,65)
    "right_hand"         # 23 (66,67,68)
    ]     
    lower_pos_idx = [1, 4, 7, 2, 5, 8]
    upper_pos_idx = [16, 18, 20, 17, 19, 21]
    lankle_idx = [7]
    rankle_idx = [8]
    lfoot_idx = [10]
    rfoot_idx = [11]
    lwrist_idx = [20]
    rwrist_idx = [21]
    
    joint_graph = [
        [0, 3, 6,  9, 12, 0, 1, 4, 7,  0, 2, 5,  8,  9, 13, 16, 18, 20,  9, 14, 17, 19, 21],
        [3, 6, 9, 12, 15, 1, 4, 7, 10, 2, 5, 8, 11, 13, 16, 18, 20, 22, 14, 17, 19, 21, 23]
    ]
    
    """Nao
    '0ROOT', '1NECK', '2HEAD', 
    '3LSHOULDER', '4LELBOW', '5LWRIST', '6RSHOULDER',  '7RELBOW',  '8RWRIST', 
    '9LHIP', '10LKNEE', '11LANKLE', '12RHIP', '13RKNEE', '14RANKLE'
    """
    idx_to_nao = [0, 12, 15, 16, 18, 20, 17, 19, 21, 1, 4, 7, 2, 5, 8]  # SMPLtoNAO
    """human urdf
    '0root'
    '1left_hip_rz', '2left_knee_rz', '3left_ankle_rz', '4left_foot_rz',
    '5right_hip_rz', '6right_knee_rz', '7right_ankle_rz', '8right_foot_rz',
    '9spine_2_rz', '10spine_3_rz', '11spine_4_rz',
    '12left_clavicle_rz', '13left_shoulder_rz', '14left_elbow_rz', '15left_lowarm_rz', '16left_hand_rz',
    '17right_clavicle_rz', '18right_shoulder_rz', '19right_elbow_rz', '20right_lowarm_rz', '21right_hand_rz',
    '22neck_rz', '23head_rz',
    """
    idx_to_humanurdf = [0, 1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 13, 16, 18, 20, 22, 14, 17, 19, 21, 23, 12, 15]  # SMPLtoURDF
    idx_to_smpl = [0, 1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 22, 12, 17, 23, 13, 18, 14, 19, 15, 20, 16, 21]  # URDFtoSMPL
    

class TaijiMocap_joint_set:
    joint_names = [
        'right_shoulder', 'right_elbow', 'right_wrist', 
        'left_shoulder', 'left_elbow', 'left_wrist', 
        'right_hip', 'right_knee', 'right_foot', 
        'left_hip', 'left_knee', 'left_foot', 
        'pelvis', 'waist', 'neck', 'clavicle', 'thorax'
    ]
    joint_graph = [[12, 13, 16, 15, 12,    9, 10, 12, 6, 7, 15, 3, 4, 15, 0, 1],
                                  [13, 16, 15, 14,    9, 10, 11,    6, 7, 8,   3, 4, 5,   0, 1, 2]]
    idx_to_nao = [12, 15, 14, 3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]  # MocaptoNAO


class TaijiHRNet_joint_set:
    """HRNET
    0nose, 1left eye, 2right eye, 3left ear, 4right ear, 
    5left_shoulder, 6right_shoulder, 
    7left_elbow, 8right_elbow, 
    9left wrist, 10right wrist, 
    11left hip, 12right hip, 
    13left knee, 14right knee, 
    15left ankle, 16right ankle,
    17mid_hip, 18pelvis, 19neck
    """
    """Nao
    '0ROOT', '1NECK', '2HEAD', 
    '3LSHOULDER', '4LELBOW', '5LWRIST', '6RSHOULDER',  '7RELBOW',  '8RWRIST', 
    '9LHIP', '10LKNEE', '11LANKLE', '12RHIP', '13RKNEE', '14RANKLE'
    """
    joint_graph = [
        [18, 19, 0, 1, 0, 2, 19, 5, 7, 19, 6,   8, 18, 11, 13, 18, 12, 14],
        [19,   0,  1, 3, 2, 4,   5, 7, 9,   6, 8, 10, 11, 13, 15, 12, 14, 16]
    ]
    idx_to_nao = [18, 19, 0, 5, 7, 9, 6, 8, 10, 11, 13, 15, 12, 14, 16]  # HRNETtoNAO


class TaijiIPMAN_joint_set:
    """
    JOINT_NAMES = [
        # 25 OpenPose joints (in the order provided by OpenPose)
        0'OP Nose', 1'OP Neck',
        2'OP RShoulder', 3'OP RElbow', 4'OP RWrist',
        5'OP LShoulder', 6'OP LElbow', 7'OP LWrist',
        8'OP MidHip',
        9'OP RHip', 10'OP RKnee', 11'OP RAnkle',
        12'OP LHip', 13'OP LKnee', 14'OP LAnkle',
        15'OP REye', 16'OP LEye',
        17'OP REar', 18'OP LEar',
        19'OP LBigToe', 20'OP LSmallToe', 21'OP LHeel',
        22'OP RBigToe', 23'OP RSmallToe', 24'OP RHeel',

        # 24 Ground Truth joints (superset of joints from different datasets)
        'Right Ankle', 'Right Knee', 'Right Hip',
        'Left Hip', 'Left Knee', 'Left Ankle',
        'Right Wrist', 'Right Elbow', 'Right Shoulder',
        'Left Shoulder', 'Left Elbow', 'Left Wrist',
        'Neck (LSP)', 'Top of Head (LSP)', 'Pelvis (MPII)', 'Thorax (MPII)', 
        'Spine (H36M)', 'Jaw (H36M)', 'Head (H36M)', 'Nose', 
        'Left Eye', 'Right Eye',
        'Left Ear', 'Right Ear'
    ]
    """
    joint_graph = [
        [8, 1, 1, 2, 3, 1, 5, 6, 8,   9,  10, 11, 24, 24,   8, 12, 13, 14, 21, 21],
        [1, 0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 24, 22, 23, 12, 13, 14, 21, 19, 20]
    ]
    idx_to_nao = [8, 1, 0, 5, 6, 7, 2, 3, 4, 12, 13, 14, 9, 10, 11]  # IPMANtoNAO


