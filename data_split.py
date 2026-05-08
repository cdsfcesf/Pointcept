import os
import shutil
import random
import numpy as np

# target = 200
path_src = './data/scannet/train'
path_dst = f'./data/scannet/train_nonormal'
if os.path.exists(path_dst):
    shutil.rmtree(path_dst)
os.mkdir(path_dst)

scenes = os.listdir(path_src)
random.shuffle(scenes)
# scenes_part = scenes[:target]
scenes_part = scenes
for scene in scenes_part:
    shutil.copytree(os.path.join(path_src, scene), os.path.join(path_dst, scene))
    normal_path = os.path.join(path_dst, scene, 'normal.npy')
    if os.path.exists(normal_path):
        normals = np.load(normal_path)
        normals = np.zeros_like(normals)
        np.save(normal_path, normals)
