"""
子进程函数文件，强化学习与环境交互收集数据和网络更新的顶层函数
"""

import os
import csv
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import torch
from func_timeout import FunctionTimedOut
from rl_env.carla_env import EnvWrapper
from rl_agent.agent import Agent
from rl_agent.buffer import Buffer
from rl_agent.normalization import RewardScaling, Normalization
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


def worker(device_id, rank, all_config, worker_switch, son_compute_done_counter, shared_model_dist, shared_grad_buffers):
    """
    训练函数
    device_id: GPU的id号
    rank： 子进程的id号
    all_config: config参数
    worker_switch: 主进程控制子进程的开关
    son_compute_done_counter:记录子进程反向传播梯度计算完成个数的计数器
    shared_model_dist: 共享模型字典
    shared_grad_buffers: 共享梯度buffer
    """

    '''参数设置'''
    rank = device_id * all_config.num_processes[0] + rank  # 对各个子进程worker的id进行分配
    all_config.rank = rank  # 每个子进程的rank
    # 选择对应的rank选择端口号、路线、场景和城镇
    all_config.port = all_config.port[rank]
    all_config.routes = all_config.routes[rank]
    all_config.scenarios = all_config.scenarios[rank]
    all_config.town = all_config.town[rank]
    all_config.scene_difficulty = all_config.scene_difficulty[rank]

    '''设置该子进程存放log、模型和路线完成率的文件'''
    # 创建该进程的目录
    process_path = os.path.join(all_config.root_path, str(all_config.rank))
    check_exist(process_path)
    # 存放模型参数的文件
    model_path = os.path.join(process_path, 'ppo_model.pth')
    best_model_path = os.path.join(process_path, 'best_ppo_model.pth')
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

    '''实例化强化学习环境，防止实例化的过程中超时，如果超时，则结束该进程'''
    try:
        env = EnvWrapper(all_config)
    except FunctionTimedOut:
        print('发生了超时')
        return

    '''实例化agent'''
    agent = Agent(all_config)
    # 如果存在该次训练的模型文件，则是仿真发生了超时，则加载该次训练的模型参数，如果不存在该次训练的模型文件，则判断是否加载预训练模型参数
    if os.path.exists(model_path):
        agent.load_snapshot(model_path)
        print(str(rank)+'加载上一次训练模型成功')
    else:
        if all_config.model_path:
            agent.load_snapshot(all_config.model_path)
            print(str(rank)+'加载预训练模型成功')

    '''实例化存储类'''
    steer_buffer = Buffer(all_config)
    throttle_buffer = Buffer(all_config)

    '''训练部分'''
    episode = 0
    steer_trajectory_reward = 0  # 记录横向控制的一个trajectory的奖励
    throttle_trajectory_reward = 0  # 记录纵向控制的一个trajectory的奖励
    episode_reward = 0  # 记录一个episode的奖励
    best_episode_reward = -np.inf  # 记录一个episode最好的奖励
    if os.path.exists(best_model_path):
        model_dict = torch.load(best_model_path, map_location=torch.device('cpu'))
        best_episode_reward = model_dict['best_reward'].item()
        print(rank, '从best_model中加载最高的奖励', best_episode_reward)
    try:
        state = None
        while state is None:
            state, observation = env.reset()
    except FunctionTimedOut:
        print('发生了超时')
        return
    command = state['command']
    measurements = state['measurements']
    latent_feature, _, privileged_info = agent.get_latent_feature(state)
    while True:
        """更新episode"""
        episode += 1
        step = 0

        '''收集一个episode的数据'''
        while True:
            '''与环境进行交互'''
            action, action_log_prob, value, steer_lidar_feature, throttle_lidar_feature, latent_feature = agent.act(latent_feature, measurements, command, observation, privileged_info)
            try:
                state, reward, done, info, action_coverage, observation = env.step(action)
            except FunctionTimedOut:
                print('发生了超时')
                return
            if rank == 0 and all_config.camera_switch:
                visualize_rgb(state['rgb'])  # 可视化RGB图像
            if done is None:  # 如果接收的一帧传感器数据不全，则重启进程，重新接收数据
                print('发生了传感器数据丢失')
                return

            if action_coverage:  # 只记录动作没有被覆盖的step的奖励
                steer_trajectory_reward += reward[0]  # steer的一个t的奖励
                throttle_trajectory_reward += reward[1]  # throttle的一个t的奖励
                episode_reward = episode_reward + reward[0] + reward[1]  # 记录一个episode的奖励

            '''存储一个step的数据'''
            if action_coverage:
                measurement = torch.tensor(measurements, dtype=torch.float)
                steer_action, throttle_action = [torch.tensor(action[0], dtype=torch.int64), torch.tensor(action[1], dtype=torch.int64)]
                steer_action_log_prob, throttle_action_log_prob = [action_log_prob[0], action_log_prob[1]]
                steer_value, throttle_value = [value[0], value[1]]
                steer_reward, throttle_reward = [torch.tensor(reward[0], dtype=torch.float), torch.tensor(reward[1], dtype=torch.float)]
                steer_mask, throttle_mask = [torch.tensor(1 - info['action_done'][0], dtype=torch.float), torch.tensor(1 - info['action_done'][0], dtype=torch.float)]
                command = torch.tensor(command, dtype=torch.int64)
                steer_buffer.insert(step, latent_feature, measurement, steer_action, steer_action_log_prob,
                                    steer_value, steer_reward, steer_mask, command)
                throttle_buffer.insert(step, latent_feature, measurement, throttle_action,
                                       throttle_action_log_prob, throttle_value, throttle_reward, throttle_mask,
                                       command)
                # steer_buffer.insert(step, latent_feature, measurement, steer_action, steer_action_log_prob, steer_value, steer_reward, steer_mask, command)
                # throttle_buffer.insert(step, latent_feature, measurement, throttle_action, throttle_action_log_prob, throttle_value, throttle_reward, throttle_mask, command)
                step += 1

            command = state['command']
            measurements = state['measurements']
            latent_feature, _, privileged_info = agent.get_latent_feature(state)

            '''如果done为真，即一个trajectory结束，则重置环境'''
            if done:
                try:
                    state = None
                    while state is None:
                        state, observation = env.reset()
                except FunctionTimedOut:
                    print('发生了超时')
                    return
                command = state['command']
                measurements = state['measurements']
                latent_feature, _, privileged_info = agent.get_latent_feature(state)
                # 记录一个trajectory的steer和throttle奖励
                logger.log("steer reward:{}, throttle reward:{} \n".format(steer_trajectory_reward, throttle_trajectory_reward))
                steer_trajectory_reward = 0
                throttle_trajectory_reward = 0

            if step >= all_config.num_steps:
                break

        # 保存一个episode最高rewards的模型参数,只保存全路径的子进程
        if episode_reward > best_episode_reward:
            best_episode_reward = episode_reward
            agent.save_snapshot(best_model_path, best_reward=best_episode_reward)
            print(f'rank:{rank}, best_episode_reward:{best_episode_reward}')
        episode_reward = 0

        """使用一个episode的数据来更新agent网络"""
        _, _, last_value, _, _, _ = agent.act(latent_feature, measurements, command, observation, privileged_info)
        last_steer_value, last_throttle_value = [last_value[0], last_value[1]]
        steer_buffer.compute_gae_rewards(last_steer_value)
        throttle_buffer.compute_gae_rewards(last_throttle_value)
        value_loss, policy_loss, ent_loss, total_loss = agent.update_policy(steer_buffer, throttle_buffer, shared_grad_buffers, worker_switch, son_compute_done_counter, shared_model_dist)

        """记录训练过程中的平均trajectory奖励和平均value、policy、ent和total损失"""
        logger.log("value loss:{}, policy loss:{}, entropy loss:{}, total loss:{} \n".format(value_loss, policy_loss, ent_loss, total_loss))

        """可以在此处添加评估策略，添加评估策略会拖慢训练速度，而且随着训练的增多，只要其成功率越来越高即正确，因为sample根据概率进行采样"""

        """保存模型参数"""
        torch.cuda.empty_cache()
        agent.save_snapshot(model_path)

        '''carla运行时间长了速度会降低，这里使用重新启动的方法来防止速度降低'''
        if episode % 8 == 0:
            print('重新启动')
            return

