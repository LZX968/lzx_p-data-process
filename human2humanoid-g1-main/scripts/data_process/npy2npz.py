import numpy as np
import argparse


parser = argparse.ArgumentParser(description='pkl')
parser.add_argument('--input_file_path', dest='input_file_path', type=str, help='The input npy file')
parser.add_argument('--output_file_path', dest='output_file_path', type=str, help='The out put npz file')

def main(args):
    # 加载原始 npy 文件
    # file_path = './motions/smpl.npy'
    data = np.load(args.input_file_path, allow_pickle=True)

    # 解包零维数组，确保是字典
    if isinstance(data, np.ndarray) and data.ndim == 0:
        data = data.item()

    # 确保文件包含必要的键
    required_keys = ['betas', 'global_orient', 'body_pose', 'transl']
    if not all(key in data for key in required_keys):
        raise KeyError(f"The file must contain the keys: {required_keys}")

    # 提取数组
    betas = data['betas']  # 这通常不变
    global_orient = data['global_orient']
    body_pose = data['body_pose']
    transl = data['transl']

    # 确保维度对齐
    if global_orient.shape[0] != body_pose.shape[0] or body_pose.shape[0] != transl.shape[0]:
        raise ValueError("Mismatch in frame counts between 'global_orient', 'body_pose', and 'transl'.")

    # 将 global_orient 添加到 body_pose 的最前面
    new_body_pose = np.hstack((global_orient, body_pose))

    # 获取总帧数，按 450 帧划分
    chunk_len = 450
    total_frames = new_body_pose.shape[0]
    num_chunks = (total_frames + chunk_len - 1) // chunk_len  # 向上取整

    # 构建分块后的数据结构
    chunked_data = {}
    start_idx = 6530
    end_idx = 6900
    chunked_data[f"smpl"] = {
            'betas': betas,  # betas 通常与帧数无关，直接保留
            'global_orient': global_orient[start_idx:end_idx],
            'pose_aa': new_body_pose[start_idx:end_idx],
            'trans': transl[start_idx:end_idx],
        }
    
    # for i in range(num_chunks):
    #     start_idx = i * chunk_len
    #     end_idx = min((i + 1) * chunk_len, total_frames)

    #     chunked_data[f"smpl_{i + 1}"] = {
    #         'betas': betas,  # betas 通常与帧数无关，直接保留
    #         'global_orient': global_orient[start_idx:end_idx],
    #         'pose_aa': new_body_pose[start_idx:end_idx],
    #         'trans': transl[start_idx:end_idx],
    #     }

    # 保存所有分块为 npz 文件
    # output_file = './JTtHhhh_npz/smpl.npz'
    # np.savez(args.output_file_path, **chunked_data)
    
    # 单独保存每个分块为 npz 文件
    for key, value in chunked_data.items():
        npz_file = {}
        npz_file[key] = value
        np.savez(f"{args.output_file_path}_{start_idx}-{end_idx}.npz", **npz_file)

    print(f"File has been successfully saved to {args.output_file_path}")

if __name__ == '__main__':
    args = parser.parse_args()
    main(args)
