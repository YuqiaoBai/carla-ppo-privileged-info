"""
这个是模型文件，create_model为顶层文件，在train.py中创建一个共享模型，在agent.py中创建私有模型模型类，模型整体框架与强化学习算法有关，具体的实现结构则根据需要制定。
"""
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from rl_agent.perception_model.networks.model import LidarCenterNet
from rl_agent.perception_model.config_file.config import GlobalConfig


def create_model(all_config, load_vae=False):
    """
    顶层模型函数，返回Vae模型和ppo代理的模型字典，并将模型放在指定的device中
    """
    '''加载感知部分模型，不需要训练，冻结'''
    if load_vae is True:
        # 初始化感知模型的config类
        with open(os.path.join(all_config.path_to_conf_file, 'config.pickle'), 'rb') as args_file:
            loaded_config = pickle.load(args_file)  # 使用pickle.load需要使用sys将包含原来类定义的文件路径添加到环境变量中
        config = GlobalConfig()
        # 使用从config.pickle中加载的配置覆盖全局配置中的默认值
        config.__dict__.update(loaded_config.__dict__)

        for file in os.listdir(all_config.path_to_conf_file):
            if file.endswith('.pth'):
                vae_model = LidarCenterNet(config)  # 实例化transfuser模型
                if config.sync_batch_norm:
                    vae_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(vae_model)
                # 从pth文件中加载模型参数
                state_dict = torch.load(os.path.join(all_config.path_to_conf_file, file), map_location=all_config.device)
                vae_model.load_state_dict(state_dict, strict=False)  # 将模型参数加载到网络中，strict=False可以从pth中只加载一部分模型参数
                vae_model.cuda(device=all_config.device)  # 将网络转移到GPU中
                vae_model.eval()  # 设置模型为评估模式
    else:
        vae_model = None

    '''加载ppo代理模型'''
    model_dict = {}  # 自定义模型字典
    # 分别创建四个命令的纵向和横向模型
    for _command in range(all_config.command_num):

        steer_encoder = Encoder()
        steer_encoder.to(all_config.device)
        if _command in all_config.freeze_model or all_config.freeze_steer:
            steer_encoder.eval()
            steer_encoder.requires_grad_(False)
        else:
            steer_encoder.train()
        model_dict['steer_encoder_' + str(_command)] = steer_encoder

        throttle_encoder = Encoder()
        throttle_encoder.to(all_config.device)
        if _command in all_config.freeze_model:
            throttle_encoder.eval()
            throttle_encoder.requires_grad_(False)
        else:
            throttle_encoder.train()
        model_dict['throttle_encoder_' + str(_command)] = throttle_encoder

        # 检查是否使用特权信息
        use_privileged = getattr(all_config, 'use_privileged_info', False)
        ppo_model_steer = ActorCritic(all_config.feature_dims, all_config.steer_num_output,
                                     all_config.hidden_dim, use_privileged_info=use_privileged)
        ppo_model_steer.to(all_config.device)
        if _command in all_config.freeze_model or all_config.freeze_steer:
            ppo_model_steer.eval()
            ppo_model_steer.requires_grad_(False)
        else:
            ppo_model_steer.train()
        model_dict['steer_ppo_' + str(_command)] = ppo_model_steer

        ppo_model_throttle = ActorCritic(all_config.feature_dims, all_config.throttle_num_output,
                                        all_config.hidden_dim, use_privileged_info=use_privileged)
        ppo_model_throttle.to(all_config.device)
        if _command in all_config.freeze_model:
            ppo_model_throttle.eval()
            ppo_model_throttle.requires_grad_(False)
        else:
            ppo_model_throttle.train()
        model_dict['throttle_ppo_' + str(_command)] = ppo_model_throttle

    return vae_model, model_dict


class Encoder(nn.Module):
    """参数量：1622528"""
    def __init__(self):
        super(Encoder, self).__init__()

        self.encoder = nn.Sequential(
            Encoder.orthogonal_init(nn.Conv2d(1512, 256, 3, 1), gain=np.sqrt(2)),
            nn.ReLU(),
            Encoder.orthogonal_init(nn.Conv2d(256, 128, 3, 1), gain=np.sqrt(2)),
            nn.ReLU(),
            Encoder.orthogonal_init(nn.Conv2d(128, 128, 3, 1), gain=np.sqrt(2)),
            nn.ReLU(),
        )

    @staticmethod
    def orthogonal_init(layer, gain=1.0):
        """正交分布初始化,边定义模型边进行初始化"""
        # 注：推荐使用layer.weight而不是layer.weight.data
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)
        return layer

    def forward(self, lidar_feature):
        """输入：(bs, 1512, 8, 8), 输出：（bs, 512）"""
        # out1:(bs, 128, 2, 2)
        out1 = self.encoder(lidar_feature)  # actor网络输出动作概率
        # feature:(bs, 512)
        feature = out1.flatten(start_dim=1)  # 直接展平，不经过flatten
        return feature


class ActorCritic(nn.Module):
    """
    ppo agent的actor网络和value网络
    支持critic网络使用特权信息（GRU预测的路径点和速度）
    """
    def __init__(self, num_input, num_output, hidden_dim=128, use_privileged_info=False, privileged_dim=20):
        super(ActorCritic, self).__init__()

        self.use_privileged_info = use_privileged_info

        # todo：将ReLU激活函数更改为Tanh激活函数，stable-baseline默认使用tanh激活函数
        # todo：将actor网络的前两次的gain从0.01改为了1.0，最后一个保持不变

        # 边创建模型边初始化
        # actor
        self.actor = nn.Sequential(
            ActorCritic.orthogonal_init(nn.Linear(num_input, hidden_dim), gain=0.01),
            nn.ReLU(),
            ActorCritic.orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=0.01),
            nn.ReLU(),
            ActorCritic.orthogonal_init(nn.Linear(hidden_dim, num_output), gain=0.01),
            nn.Softmax(dim=-1)
        )

        # critic
        if self.use_privileged_info:
            # 常规特征处理分支
            self.critic_feature_branch = nn.Sequential(
                ActorCritic.orthogonal_init(nn.Linear(num_input, hidden_dim), gain=1.0),
                nn.ReLU(),
            )

            # 特权信息处理分支
            self.critic_privileged_branch = nn.Sequential(
                ActorCritic.orthogonal_init(nn.Linear(privileged_dim, hidden_dim//2), gain=1.0),
                nn.ReLU(),
            )

            # 融合网络
            self.critic_fusion = nn.Sequential(
                ActorCritic.orthogonal_init(nn.Linear(hidden_dim + hidden_dim//2, hidden_dim), gain=1.0),
                nn.ReLU(),
                ActorCritic.orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
            )
        else:
            # 原始critic网络
            self.critic = nn.Sequential(
                ActorCritic.orthogonal_init(nn.Linear(num_input, hidden_dim), gain=1.0),
                nn.ReLU(),
                ActorCritic.orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=1.0),
                nn.ReLU(),
                ActorCritic.orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
            )

    @staticmethod
    def orthogonal_init(layer, gain=1.0):
        """正交分布初始化,边定义模型边进行初始化"""
        # 注：推荐使用layer.weight而不是layer.weight.data
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)
        return layer

    def forward(self, x, privileged_info=None):
        """前向传播"""
        prob = self.actor(x)  # actor网络输出动作概率

        if self.use_privileged_info and privileged_info is not None:
            # 使用特权信息的critic网络
            feature_out = self.critic_feature_branch(x)
            privileged_out = self.critic_privileged_branch(privileged_info)
            fused_feature = torch.cat([feature_out, privileged_out], dim=-1)
            value = self.critic_fusion(fused_feature)
        else:
            # 原始critic网络
            value = self.critic(x)  # critic网络输出状态价值

        return prob, value
