import joblib
import numpy as np
import sys
import pickle

# 使用joblib加载数据
# path = "data/data/MotionPRO/MotionPRO_Retargeted/csy_2024-07-29-09-58-38_h2o_450-900.pkl"
# data = joblib.load(path)
# print(data.keys())
# print(data['smpl'].keys())
# # dict_keys(['root_trans_offset', 'pose_aa', 'dof', 'root_rot', 'fps'])
# print(data['smpl']['root_trans_offset'].shape)  # (450, 3)
# print(data['smpl']['pose_aa'].shape)  # (450, 27, 3)
# print(data['smpl']['dof'].shape)  # (450, 23)
# print(data['smpl']['root_rot'].shape)  # (450, 4)
# print(data['smpl']['fps'])  # 30
# print(data['smpl']['pose_aa'][:, -3:])

subject_id = 'Subject1'
seq = 'MOCAP_MRK_1_stageii'
path = f'/media/louie/data/Taiji/data_processed/smpl_gt/mosh_result/{subject_id}/{seq}.pkl'
with open(path, 'rb') as f:
    data = pickle.load(f)
    
print(data.keys())
# dict_keys(['fullpose', 'trans', 'stageii_debug_details', 'betas', 'markers_latent', 'latent_labels', 'marker_meta', 'markers_latent_vids', 'stagei_debug_details'])
print(data['betas'].shape)
print(data['fullpose'].shape)
print(data['trans'].shape)

betas = data['betas'][:10]
poses = data['fullpose'].reshape(-1, 55, 3)[:, :24, :]
body_pose = poses.reshape(-1, 72)
global_orient = poses[:, 0, :]
transl = data['trans']

print('beta shape:', betas.shape)
print('global_orient shape:', global_orient.shape)
print('body_pose shape:', body_pose.shape)
print('transl shape:', transl.shape)

# ----->
# beta shape: (10,)
# global_orient shape: (450, 3)
# pose_aa shape: (450, 72)
# transl shape: (450, 3)
output_file_path = 'data/data/TMM100'
chunked_data = {}
start_idx = 900
end_idx = 5000
chunked_data[f"smpl"] = {
            'betas': betas,
            'global_orient': global_orient[start_idx:end_idx],
            'pose_aa': body_pose[start_idx:end_idx],
            'trans': transl[start_idx:end_idx],
        }

for key, value in chunked_data.items():
     npz_file = {}
     npz_file[key] = value
     np.savez(f"{output_file_path}/{subject_id}_{seq}_{start_idx}-{end_idx}.npz", **npz_file)

print(f"File has been successfully saved to {output_file_path}/{subject_id}_{seq}_{start_idx}-{end_idx}.npz")
