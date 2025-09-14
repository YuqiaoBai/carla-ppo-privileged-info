"""
存储一个episode数据的类文件，强化学习算法需要
"""

import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler


class Buffer(object):
    def __init__(self, all_config):
        self.all_config = all_config

        self.states = torch.zeros(all_config.num_steps, 1512, 8, 8).to(all_config.device)
        self.measurements = torch.zeros(all_config.num_steps, 3).to(all_config.device)
        self.actions = torch.zeros((all_config.num_steps, 1)).to(all_config.device)
        self.action_log_probs = torch.zeros(all_config.num_steps, 1).to(all_config.device)
        # 因为values要计算最后一个状态的状态价值，所以样本个数为num_steps+1
        self.values = torch.zeros(all_config.num_steps + 1, 1).to(all_config.device)
        self.rewards = torch.zeros(all_config.num_steps, 1).to(all_config.device)
        self.masks = torch.zeros(all_config.num_steps, 1).to(all_config.device)
        self.advantages = torch.zeros(all_config.num_steps, 1).to(all_config.device)
        self.commands = torch.zeros((all_config.num_steps, 1)).to(all_config.device)

    def insert(self, step, state, measurement, action, action_log_prob, value, reward, mask, command):
        """
        添加数据,添加的数据必须为tensor类型
        """
        self.states[step].copy_(state.squeeze())
        self.measurements[step].copy_(measurement.squeeze())
        self.actions[step].copy_(action.squeeze())
        self.action_log_probs[step].copy_(action_log_prob.squeeze())
        self.values[step].copy_(value.squeeze())
        self.rewards[step].copy_(reward.squeeze())
        self.masks[step].copy_(mask.squeeze())
        self.commands[step].copy_(command.squeeze())

    def compute_gae_rewards(self, last_value):
        """
        计算gae形式的预期回报和gae优势函数
        """
        self.values[-1].copy_(last_value)
        gae = torch.tensor(0, dtype=torch.float)
        for step in reversed(range(self.all_config.num_steps)):
            delta = self.rewards[step] + self.all_config.gamma * self.values[step + 1] * self.masks[step] - self.values[step]  # 计算时序差分误差
            gae = delta + self.all_config.gamma * self.all_config.lamda * self.masks[step] * gae  # 使用gae的优势函数
            self.advantages[step].copy_(gae)  # gae优势函数
            self.rewards[step].copy_(gae + self.values[step])  # gae形式的预期奖励
        # Trick: advantage normalization
        self.advantages.copy_((self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8))

    def feed_forward_generator(self):
        sampler = BatchSampler(SubsetRandomSampler(range(0, self.all_config.num_steps)), self.all_config.mini_batch_size, drop_last=False)

        for indices in sampler:
            states = self.states[indices]
            measurements = self.measurements[indices]
            actions = self.actions[indices]
            action_log_probs = self.action_log_probs[indices]
            values = self.values[indices]
            rewards = self.rewards[indices]
            masks = self.masks[indices]
            advantages = self.advantages[indices]
            commands = self.commands[indices]

            yield states, measurements, actions, action_log_probs, values, rewards, masks, advantages, commands
