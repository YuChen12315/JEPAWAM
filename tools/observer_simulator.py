import os
import json
import random
import numpy as np
import pandas as pd
from PIL import Image



class ObserverSimulator:
    def __init__(self, data_dir):
        self.root = data_dir
        self.step_cnt = 0
        colors_path = os.path.join(data_dir, 'colors')
        frames = sorted(os.listdir(colors_path))
        self.max_step = sum(1 for f in frames if f.endswith('0.jpg'))
        self.label_df = pd.read_pickle(os.path.join(data_dir, 'data.pkl'))
        self.label_df = self.label_df.iloc[0:self.max_step]

    def step(self, step_cnt=None) -> dict:
        if step_cnt is not None:
            self.step_cnt = step_cnt
        else:
            self.step_cnt += 1
        if self.step_cnt >= self.max_step:
            raise Exception("Step count exceeds max step")

        img1_path = os.path.join(self.root, 'colors', f'{str(self.step_cnt).zfill(6)}_color_0.jpg')
        img2_path = os.path.join(self.root, 'colors', f'{str(self.step_cnt).zfill(6)}_color_1.jpg')
        tac1_path = os.path.join(self.root, 'tactiles', f'{str(self.step_cnt).zfill(6)}_left_ee_tactile.npy')
        tac2_path = os.path.join(self.root, 'tactiles', f'{str(self.step_cnt).zfill(6)}_right_ee_tactile.npy')


        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)
        tac1 = np.load(tac1_path)
        tac2 = np.load(tac2_path)
        obs_state = self.label_df.iloc[self.step_cnt]['left_obs'] + self.label_df.iloc[self.step_cnt]['right_obs'] + self.label_df.iloc[self.step_cnt]['head_obs']

        return {
            'img1': img1,
            'img2': img2,
            'tac1': tac1,
            'tac2': tac2,
            'obs_state': obs_state}

    def reset(self):
        self.step_cnt = 0



if __name__ == "__main__":
    import time
    import matplotlib.pyplot as plt
    data_dir = "/home/yu/yu_workspace/datasets/task3/data-t3-1/episode_0000/"
    observer_simulator = ObserverSimulator(data_dir)
    for i in range(observer_simulator.max_step):
        obs = observer_simulator.step()
        print(obs['obs_state'])
        plt.imshow(obs['img1'])
        plt.show()
        plt.imshow(obs['img2'])
        plt.show()
        time.sleep(0.1)
        