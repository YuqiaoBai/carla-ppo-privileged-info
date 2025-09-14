import os
import csv
import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from func_timeout import FunctionTimedOut
from rl_env.carla_env import EnvWrapper
from rl_agent.agent import Agent
from utils.logger import logger, setup_logger
from utils.tools import check_exist


def visualize_rgb(obs):
    obs = obs.transpose(1, 2, 0)  # 将通道转换到后面
    obs = np.array(obs, dtype=np.uint8)
    img = Image.fromarray(obs)
    plt.axis('off')
    plt.imshow(img)
    plt.draw()
    plt.pause(0.1)
    plt.clf()


def test_worker(rank, all_config):

    all_config.rank = rank

    '''参数设置'''
    # 选择对应的rank选择端口号、路线、场景和城镇、场景复杂度
    all_config.port = all_config.port[rank]
    all_config.routes = all_config.routes[rank]
    all_config.scenarios = all_config.scenarios[rank]
    all_config.town = all_config.town[rank]
    all_config.scene_difficulty = all_config.scene_difficulty[rank]
    all_config.weather_option = all_config.weather_option[rank]

    '''选择GPU设备'''
    all_config.device = torch.device('cuda:' + str(all_config.device[rank]))

    '''设置该子进程存放log和路线完成率的文件'''
    # 创建该进程的目录
    process_path = os.path.join(all_config.root_path, str(rank))
    check_exist(process_path)
    # 记录完成率的文件
    average_completion_ratio_path = os.path.join(process_path, 'completion_ratio.csv')
    if not os.path.exists(average_completion_ratio_path):
        with open(average_completion_ratio_path, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["route_index", "completion_ratio"])
    all_config.average_completion_ratio_path = average_completion_ratio_path
    # 创建记录log的文件，记录logger.log的语句，如果已经存在，则接着记录
    work_dir = process_path
    setup_logger(work_dir, log_dir=work_dir)
    # 记录当前路线索引的文件
    current_index = os.path.join(process_path, 'current_index.txt')
    all_config.current_index = current_index

    '''实例化强化学习环境，防止实例化的过程中超时，如果超时，则结束该进程'''
    try:
        env = EnvWrapper(all_config)
    except FunctionTimedOut:
        print('发生了超时')
        return

    '''实例化五个agent，并加载相应的模型参数'''
    agent = Agent(all_config)
    agent.load_snapshot(all_config.model_path0)
    print('加载agent成功')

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

    '''测试部分'''
    # 一直进行测试，直到超时才停止
    while True:

        # reset环境，超时则结束该进程
        try:
            state = None
            while state is None:
                state, observation = env.reset()
        except FunctionTimedOut:
            print('发生了超时')
            return
        command = state['command']
        measurements = state['measurements']
        latent_feature, red_state = agent.get_latent_feature(state)

        # 循环执行环境直至完成或失败
        done = False
        while not done:

            # agent做动作
            action, _, _ = agent.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action1, _, _ = agent1.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action2, _, _ = agent2.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action3, _, _ = agent3.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action4, _, _ = agent4.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action5, _, _ = agent5.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action6, _, _ = agent6.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            action7, _, _ = agent7.act(latent_feature, measurements, command, observation)  # 根据动作概率随机采样
            # action = agent.evaluate(latent_feature, measurements, command, observation)  # 取最大概率动作，这个误差太大，失败率太高了，速度比act快很多。

            # 环境执行动作并返回下一场景，如果超时或者传感器数据丢失则停止该进程
            try:
                state, _, done, _, _, observation = env.step([action, action1, action2, action3, action4, action5, action6, action7], test=True, red_state=red_state)
            except FunctionTimedOut:
                print('发生了超时')
                return
            if done is None:  # 如果接收的一帧传感器数据不全，则重启进程，重新接收数据
                print('发生了传感器数据丢失')
                return
            # visualize_rgb(state['rgb'])  # 不可视化RGB图像会大大加快测试速度
            command = state['command']
            measurements = state['measurements']
            latent_feature, red_state = agent.get_latent_feature(state)
