import glob
import os
import sys
import pdb
import os.path as osp

from sympy.vector.implicitregion import conic_coeff

sys.path.append(os.getcwd())

from smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonMotion, SkeletonState
from scipy.spatial.transform import Rotation as sRot
import numpy as np
import torch
from phc.smpllib.smpl_parser import (
    SMPL_Parser,
    SMPLH_Parser,
    SMPLX_Parser,
    SMPL_BONE_ORDER_NAMES,
)
import joblib
from phc.utils.rotation_conversions import axis_angle_to_matrix
from phc.utils.torch_g1_humanoid_batch import Humanoid_Batch
from torch.autograd import Variable
from tqdm import tqdm
import argparse

def load_motionpro_data(entry_data):
    # entry_data = dict(np.load(open(data_path, "rb"), allow_pickle=True))

    root_trans = entry_data['trans']
    pose_aa = np.concatenate([entry_data['pose_aa'][:, :66], np.zeros((root_trans.shape[0], 6))], axis=-1)
    betas = entry_data['betas']
    # gender = entry_data['gender']
    N = pose_aa.shape[0]
    return {
        "pose_aa": pose_aa,
        "trans": root_trans,
        "betas": betas,
        "fps": 30
    }
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion_root", type=str, default="/data/AMASS/AMASS_Complete")
    parser.add_argument("--npz", type=str, default="/data/AMASS/AMASS_Complete/xxx.npz")
    parser.add_argument("--output", type=str, default="xxx.pkl")
    args = parser.parse_args()

    device = torch.device("cuda")

    g1_rotation_axis = torch.tensor([[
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

    ]]).to(device)

    # h1_joint_names = ['pelvis',
    #                   'left_hip_yaw_link', 'left_hip_roll_link', 'left_hip_pitch_link', 'left_knee_link',
    #                   'left_ankle_link',
    #                   'right_hip_yaw_link', 'right_hip_roll_link', 'right_hip_pitch_link', 'right_knee_link',
    #                   'right_ankle_link',
    #                   'torso_link', 'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link',
    #                   'left_elbow_link',
    #                   'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link',
    #                   'right_elbow_link']
    #
    # h1_joint_names_augment = h1_joint_names + ["left_hand_link", "right_hand_link"]
    # h1_joint_pick = ['pelvis', "left_knee_link", "left_ankle_link", 'right_knee_link', 'right_ankle_link',
    #                  "left_shoulder_roll_link", "left_elbow_link", "left_hand_link", "right_shoulder_roll_link",
    #                  "right_elbow_link", "right_hand_link", ]
    # smpl_joint_pick = ["Pelvis", "L_Knee", "L_Ankle", "R_Knee", "R_Ankle", "L_Shoulder", "L_Elbow", "L_Hand",
    #                    "R_Shoulder", "R_Elbow", "R_Hand"]
    # h1_joint_pick_idx = [h1_joint_names_augment.index(j) for j in h1_joint_pick]
    # smpl_joint_pick_idx = [SMPL_BONE_ORDER_NAMES.index(j) for j in smpl_joint_pick]
    g1_joint_names = ['pelvis',
                      'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link',
                      'left_ankle_pitch_link', 'left_ankle_roll_link',
                      'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link',
                      'right_ankle_pitch_link', 'right_ankle_roll_link',
                      'waist_yaw_link', 'waist_roll_link', 'waist_pitch_link',
                      'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link',
                      'left_elbow_link',
                      'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link',
                      'right_elbow_link']
    g1_joint_names_augment = g1_joint_names + ["left_hand_link", "right_hand_link"]
    g1_joint_pick = ['pelvis',
                     "left_knee_link", "left_ankle_pitch_link",
                     "right_knee_link", "right_ankle_pitch_link",
                     "left_shoulder_roll_link", "left_elbow_link","left_hand_link",
                     "right_shoulder_roll_link", "right_elbow_link","right_hand_link"]
    smpl_joint_pick = ["Pelvis",
                       "L_Knee", "L_Ankle",
                       "R_Knee", "R_Ankle",
                       "L_Shoulder", "L_Elbow","L_Hand",
                       "R_Shoulder", "R_Elbow","R_Hand"]
    g1_joint_pick_idx = [g1_joint_names_augment.index(j) for j in g1_joint_pick]
    smpl_joint_pick_idx = [SMPL_BONE_ORDER_NAMES.index(j) for j in smpl_joint_pick]


    smpl_parser_n = SMPL_Parser(model_path="data/smpl", gender="neutral")
    smpl_parser_n.to(device)

    shape_new, scale = joblib.load("data/g1/shape_optimized_asap.pkl")
    shape_new = shape_new.to(device)
    # print("shape_new", shape_new.shape)  # torch.Size([1, 10])

    motion_root = args.motion_root
    npz_loc = args.npz
    output = args.output
    all_npz_files = glob.glob(f"{motion_root}/{npz_loc}", recursive=True)
    split_len = len(motion_root.split("/"))

    key_name_to_files = {
        "0-" + "_".join(file_path.split("/")[split_len:]).replace(".npz", ""): file_path
        for file_path in all_npz_files
    }
    
    g1_fk = Humanoid_Batch(device=device)
    data_dump = {}
    pbar = tqdm(key_name_to_files.items())
    for base_key, npz_path in pbar:
        npz_data =dict(np.load(open(npz_path, "rb"), allow_pickle=True))

        for seq_key in npz_data.keys():
            data_key = f"{base_key}/{seq_key}"
            print(f"Processing {data_key}")
            motion_data = load_motionpro_data(npz_data[seq_key].item())
            root_trans = motion_data['trans']
            pose_aa = np.concatenate([motion_data['pose_aa'][:, :66], np.zeros((root_trans.shape[0], 6))], axis=-1)
            # pose_aa = np.concatenate([amass_data['pose_aa'][:, 0:3],
            #                     np.zeros((root_trans.shape[0], 45)), 
            #                     amass_data['pose_aa'][:, 48:60],
            #                     np.zeros((root_trans.shape[0], 12))],
            #                     axis=-1)
            betas = motion_data['betas']
            # gender = amass_data['gender']
            N = pose_aa.shape[0]

            skip = 1
            trans = torch.from_numpy(motion_data['trans'][::skip]).float().to(device)
            # trans = trans - torch.tensor([0.0, 0.0, root_z_offset]).to(device)
            # print("trans", trans)
            # trans_zero = torch.zeros_like(trans).float().to(device)
            N_skip = trans.shape[0]
            first_rot = motion_data['pose_aa'][0:1,0:3]
            # amass_data['pose_aa'][:,0:3] = first_rot
            pose_aa_walk = torch.from_numpy(
                np.concatenate((motion_data['pose_aa'][::skip, :66], np.zeros((N_skip, 6))), axis=-1)).float().to(device)
            # pose_aa_walk = torch.from_numpy(np.concatenate([amass_data['pose_aa'][:, 0:3],
            #                     np.zeros((root_trans.shape[0], 45)), 
            #                     amass_data['pose_aa'][:, 48:60],
            #                     np.zeros((root_trans.shape[0], 12))],
            #                     axis=-1)).float().to(device)
            verts, joints = smpl_parser_n.get_joints_verts(pose_aa_walk, torch.zeros((1, 10)).to(device), trans)
            offset = joints[:, 0] - trans
            root_trans_offset = trans + offset
            # print("root_trans_offset", root_trans_offset)
            # import pdb; pdb.set_trace()

            # pose_aa_h1 = np.repeat(np.repeat(sRot.identity().as_rotvec()[None, None, None,], 22, axis=2), N, axis=1)
            # pose_aa_h1[..., 0, :] = (sRot.from_rotvec(pose_aa_walk.cpu().numpy()[:, :3]) * sRot.from_quat(
            #     [0.5, 0.5, 0.5, 0.5]).inv()).as_rotvec()
            # pose_aa_h1 = torch.from_numpy(pose_aa_h1).float().to(device)
            pose_aa_g1 = np.repeat(np.repeat(sRot.identity().as_rotvec()[None, None, None,], 26, axis=2), N_skip, axis=1)
            pose_aa_g1[..., 0, :] = (sRot.from_rotvec(pose_aa_walk.cpu().numpy()[:, :3]) * sRot.from_quat(
                [0.5, 0.5, 0.5, 0.5]).inv()).as_rotvec()
            pose_aa_g1 = torch.from_numpy(pose_aa_g1).float().to(device)
            gt_root_rot = torch.from_numpy((sRot.from_rotvec(pose_aa_walk.cpu().numpy()[:, :3]) * sRot.from_quat(
                [0.5, 0.5, 0.5, 0.5]).inv()).as_rotvec()).float().to(device)
            # gt_root_rot = gt_root_rot.float().to(device)
            # import pdb; pdb.set_trace()
            # gt_root_rot = torch.from_numpy((sRot.from_quat([0.5, 0.5, 0.5, 0.5])).inv().as_rotvec()).float().to(device)

            dof_pos = torch.zeros((1, N_skip, 23, 1)).to(device)
            dof_pos_new = Variable(dof_pos, requires_grad=True)
            optimizer_pose = torch.optim.Adadelta([dof_pos_new], lr=100)

            for iteration in range(500):
                verts, joints = smpl_parser_n.get_joints_verts(pose_aa_walk, shape_new, trans)
                pose_aa_g1_new = torch.cat(
                    [gt_root_rot[None, :, None], g1_rotation_axis * dof_pos_new, torch.zeros((1, N_skip, 3, 3)).to(device)],
                    axis=2).to(device)
                fk_return = g1_fk.fk_batch(pose_aa_g1_new, root_trans_offset[None,])

                diff = fk_return['global_translation_extend'][:, :, g1_joint_pick_idx] - joints[:, smpl_joint_pick_idx]
                loss_g = diff.norm(dim=-1).mean()
                loss = loss_g

                # pbar.set_description_str(f"{iteration} {loss.item() * 1000}")

                optimizer_pose.zero_grad()
                loss.backward()
                optimizer_pose.step()

                dof_pos_new.data.clamp_(g1_fk.joints_range[:, 0, None], g1_fk.joints_range[:, 1, None])

            dof_pos_new.data.clamp_(g1_fk.joints_range[:, 0, None], g1_fk.joints_range[:, 1, None])
            pose_aa_g1_new = torch.cat(
                [gt_root_rot[None, :, None], g1_rotation_axis * dof_pos_new, torch.zeros((1, N_skip, 3, 3)).to(device)], axis=2)
            fk_return = g1_fk.fk_batch(pose_aa_g1_new, root_trans_offset[None,])
            
            root_trans_offset_dump = root_trans_offset.clone()

            root_trans_offset_dump[..., 2] -= fk_return.global_translation[..., 2].min().item() - 0.01
            # root_trans_offset_dump[..., 2] -= 0.08
            # root_trans_offset_dump[..., 0] = 0.
            # root_trans_offset_dump[..., 1] = 0.
            # gt_root_rot[..., 0] = 0. 
            # gt_root_rot[..., 1] = 0. 
            # gt_root_rot[..., 2] = 0. 
            data_dump[seq_key] = {
                "root_trans_offset": root_trans_offset_dump.squeeze().cpu().detach().numpy(),
                "pose_aa": pose_aa_g1_new.squeeze().cpu().detach().numpy(),
                "dof": dof_pos_new.squeeze().detach().cpu().numpy(),
                "root_rot": sRot.from_rotvec(gt_root_rot.cpu().numpy()).as_quat(),
                "fps": 30
            }
            if seq_key == 'smpl_10':
                break
            print(f"dumping {seq_key} for testing, remove the line if you want to process all data")


    joblib.dump(data_dump, output)