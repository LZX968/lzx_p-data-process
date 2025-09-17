import joblib
import numpy as np
import sys


path = '/home/louie/workspace/robot_imitation_g1/data/data/MotionPRO/MotionPRO_Retargeted/csy_2024-07-29-09-58-38_h2o_450-900.pkl'
data = joblib.load(path)
print(data['smpl'].keys())
length = data['smpl']['pressure_offset'].shape[0]
for i in range(length):
    print(data['smpl']['pressure_offset'][i])
