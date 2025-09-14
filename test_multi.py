import os
import sys
# 这部分必须放在前面
# 在主函数中加入python包的目录（sys.path是加载python包的路径）和设置环境变量（os.environ是设置环境变量）
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla')
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg')
sys.path.append('rl_env/leaderboard')
sys.path.append('rl_env/scenario_runner')
sys.path.append('rl_agent/perception_model/config_file')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 设置执行程序的gpuid

import csv
import time
import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from utils.meta.config import Config
from rl_env.carla_env import EnvWrapper
from rl_agent.agent import Agent

from utils.tools import check_exist
from utils.logger import logger, setup_logger


def visualize_rgb(obs):
    obs = obs.transpose(1, 2, 0)  # 将通道转换到后面
    obs = np.array(obs, dtype=np.uint8)
    img = Image.fromarray(obs)
    plt.axis('off')
    plt.imshow(img)
    plt.draw()
    plt.pause(0.1)
    plt.clf()


if __name__ == '__main__':
    all_config = Config.fromfile("rl_agent/config_files/test_config.py")

    eval_episode = all_config.eval_episode  # 评估轮数

    device = all_config.device
    if device == -1:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:" + str(device))
    all_config.device = device

    # 设置本次训练的目录：根目录/日期/时间
    path = all_config.root_path
    local_time = str(time.strftime("%m-%d/%H-%M-%S", time.localtime()))
    path = os.path.join(path, local_time)
    check_exist(path)
    logger.log('results were saved in {} '.format(path))
    # 设置存放log和路线完成率的文件
    average_completion_ratio_path = os.path.join(path, 'completion_ratio.csv')
    with open(average_completion_ratio_path, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["route_index", "completion_ratio"])
    all_config.average_completion_ratio_path = average_completion_ratio_path
    # 创建记录log的文件，记录logger.log的语句
    work_dir = path
    setup_logger(work_dir, log_dir=work_dir)
    # 记录当前路线索引的文件
    current_index = os.path.join(path, 'current_index.txt')
    all_config.current_index = current_index

    # 2. 创建评估环境
    env = EnvWrapper(all_config)

    # 3. 创建agent并加载模型
    agent = Agent(all_config)
    agent.load_snapshot(all_config.model_path0)
    print('加载agent0成功')

    agent1 = Agent(all_config)
    agent1.load_snapshot(all_config.model_path1)
    print('加载agent1成功')

    agent2 = Agent(all_config)
    agent2.load_snapshot(all_config.model_path2)
    print('加载agent2成功')

    agent3 = Agent(all_config)
    agent3.load_snapshot(all_config.model_path3)
    print('加载agent3成功')

    agent4 = Agent(all_config)
    agent4.load_snapshot(all_config.model_path4)
    print('加载agent4成功')

    agent5 = Agent(all_config)
    agent5.load_snapshot(all_config.model_path5)
    print('加载agent5成功')

    agent6 = Agent(all_config)
    agent6.load_snapshot(all_config.model_path6)
    print('加载agent6成功')

    agent7 = Agent(all_config)
    agent7.load_snapshot(all_config.model_path7)
    print('加载agent7成功')

    for episode in range(eval_episode):

        state = None
        while state is None:
            state, observation = env.reset()

        command = state['command']
        measurements = state['measurements']
        latent_feature, red_state = agent.get_latent_feature(state)
        done = False
        while not done:
            action, _, _ = agent.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action1, _, _ = agent1.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action2, _, _ = agent2.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action3, _, _ = agent3.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action4, _, _ = agent4.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action5, _, _ = agent5.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action6, _, _ = agent6.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action7, _, _ = agent7.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样

            # action = agent.evaluate(latent_feature, measurements, command, observation)  # 取最大概率动作，这个误差太大，失败率太高了，速度比act快很多。
            state, _, done, _, _, observation = env.step([action, action1, action2, action3, action4, action5, action6, action7], test=True, red_state=red_state)
            # visualize_rgb(state['rgb'])  # 不可视化RGB图像会大大加快测试速度
            command = state['command']
            measurements = state['measurements']
            latent_feature, red_state = agent.get_latent_feature(state)
    print('Evaluation done. Results are saved under {}.'.format(average_completion_ratio_path))
