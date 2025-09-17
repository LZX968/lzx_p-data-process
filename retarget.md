python scripts/data_process/npy2npz.py --input_file_path "/home/lzx/project/motionpro_data/Toy_Sequence/2024-07-29-09-58-38/smpl.npy" --output_file_path "/home/lzx/project/motionpro_data/human2humanoid-g1-main/output_data/toy/"

python scripts/data_process/grad_fit_g1_motionpro.py --motion_root=/media/louie/data/H2O/data_npz --npz="/home/lzx/project/motionpro_data/human2humanoid-g1-main/output_data/toy_6530-6900.^Cz" --output="/home/lzx/p
roject/motionpro_data/human2humanoid-g1-main/output_data/toy/toy_6530-6900.pkl"

python scripts/vis/vis_motion.py

python motion_retarget_g1.py 

python count_pkl_contact_mask.py robot=unitree_g1_29dof_anneal_23dof +input_folder='/home/lzx/project/motionpro_data/motion_retarget_g1-main/data/data/MotionPRO/MotionPRO_Retargeted' +target_folder='example/motion_data/'

