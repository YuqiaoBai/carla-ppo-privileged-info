#!/usr/bin/env python

"""
强化学习环境
"""

from __future__ import print_function

import time

from func_timeout import func_set_timeout

from rl_env.carla_core import CarlaCore
from rl_agent.experiment import Experiment


class EnvWrapper:

    @func_set_timeout(20)
    def __init__(self, config):

        self._step = 0
        self.config = config

        # 初始化carla环境
        self.core = CarlaCore(config)

        # 初始化实验配置
        self.experiment = Experiment(config, self.core)

    @func_set_timeout(15)
    def reset(self):
        """
        重置环境，返回第一帧的状态量（即网络要使用的量，相比于观测量是计算奖励也要使用的）
        """
        self._step = 0  # 计算奖励函数用

        # 1. 重置场景（路线场景[包括背景场景和自定义场景]、传感器和自我车辆）
        self.core.reset_scenario()

        # 2. 重置实验变量
        self.experiment.reset_experiment()

        observation = None
        first = True
        while observation is None:
            if first:
                frame_skip_times = self.config.action_exe_step + 1
                first = False
            else:
                frame_skip_times = self.config.action_exe_step
            for step in range(frame_skip_times):
                # 3. tick，获取新的一帧原始传感器数据
                sensor_data = self.core.tick(None)

                # 4. 分别处理不同帧的传感器数据，将传感器数据转换为实验需要的观测量，
                observation = self.experiment.get_observation(step, sensor_data, [0, 0, 1])

        # 环境检查判断
        if self.experiment.env_check(observation):
            return None, None

        # 5. 将观测量转换为状态量
        state, _, _ = self.experiment.get_state(observation)

        return state, observation

    # 加入超时异常，防止程序卡死
    @func_set_timeout(8)
    def step(self, action, test=False, red_state=False):
        """
        计算环境的一个新tick，以返回新的观测值以及奖励
        action的数据类型为int64的列表
        这个方法是收集数据过程中，导致卡顿的直接原因，这个方法占用了约0.2s左右的时间。
        """
        self._step += 1

        # 0.将网络输出的离散动作转换为[steer, throttle, brake]的连续动作输出
        control, action_coverage = self.experiment.compute_action(action, test, red_state)

        # 一个动作循环2次
        for step in range(self.config.action_exe_step):
            # 1. tick，获取新的一帧传感器数据
            sensor_data = self.core.tick(control)  # 这部分占用了较多的时间，主要使用在了carla的tick方法上，使用了大约0.15秒左右的时间，无法修改。
            if sensor_data is None:
                return None, None, None, None, None, None

            # 2. 将传感器数转换为实验需要的观测量
            observation = self.experiment.get_observation(step, sensor_data, control)  # 这部分占用了较多的时间，主要浪费在图像压缩和解压缩部分，使用了0.025秒左右的时间。

        # 3. 将观测量转换为状态量
        state, dis, theta = self.experiment.get_state(observation)

        # 4. 计算奖励和done
        rewards, done, info = self.experiment.compute_reward(observation, dis, theta, self._step, action_coverage)

        # 测试时，计算突然出现的指标
        if self.config.scenarios != 'rl_env/nocrash_scenarios/empty_scenario.json' and not self.config.training:
            self.experiment.calculate_active_brake_index(observation, self._step)

        return state, rewards, done, info, action_coverage, observation
