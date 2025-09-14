"""
agent文件，该类最重要的方法有与环境进行交互的act方法和更新策略的update方法
"""
import random
import time
import torch
import numpy as np
from torch.distributions.categorical import Categorical
from rl_agent.models import create_model


class Agent(object):
    def __init__(self, all_config):
        self.all_config = all_config
        self.step = 0  # 用于保存可视化文件

        # 创建模型（感知部分模型和决策部分模型）
        self.vae_model, self.model_dict = create_model(all_config, load_vae=True)

    @torch.inference_mode()
    def get_latent_feature(self, state):
        """
        使用预训练的感知模型来获取潜在特征
        输入state，输出潜在特征和特权信息
        """
        # rgb: (3, 256, 1024)
        image_np = np.array(state['rgb'], dtype=np.float32)
        # lidar:(lidar_seq, 256, 256)，现在 lidar_seq=1
        lidar = np.array(state['lidar'], dtype=np.float32)

        '''感知模型要有batch_size，batch_size至少为1'''
        # image:(1, 3, 256, 1024)
        image = torch.from_numpy(image_np).unsqueeze(0).to(self.all_config.device)
        # lidar:(1, lidar_seq, 256, 256)，现在 lidar_seq=1
        lidar = torch.from_numpy(lidar).unsqueeze(0).to(self.all_config.device)

        # 准备输入参数给感知模型（use_tp=False时target_point不会被使用）
        ego_vel = np.array([[state.get('speed', 0.0)]], dtype=np.float32)
        ego_vel = torch.from_numpy(ego_vel).to(self.all_config.device)

        # target_point不会被使用（use_tp=False），但forward方法仍需要这个参数
        target_point_tensor = torch.zeros((1, 2), dtype=torch.float32, device=self.all_config.device)

        # 使用当前状态中的实际command而不是假设的
        current_command = state.get('command', 2)  # 默认为2（直行）
        command = torch.zeros((1, 6), device=self.all_config.device)
        if 0 <= current_command < 6:  # 确保命令索引合法
            command[0, current_command] = 1.0

        with torch.no_grad():
            pred_wp, pred_target_speed, pred_checkpoint, pred_semantic, pred_bev_semantic, pred_depth, \
            pred_bounding_box, attention_weights, pred_wp_1, selected_path = self.vae_model.forward(
                image, lidar, target_point_tensor, ego_vel, command)

            fused_features = self.vae_model.get_latent_feature(rgb=image, lidar_bev=lidar)
            # print("fused_features shape:", fused_features.shape)

            # 处理特权信息（不假设维度，动态计算）
            privileged_info = None
            if hasattr(self.all_config, 'use_privileged_info') and self.all_config.use_privileged_info:
                if pred_wp is not None and pred_target_speed is not None:
                    # 路径点展平：(batch_size, num_waypoints, 2) -> (batch_size, num_waypoints*2)
                    waypoints_flat = pred_wp.view(pred_wp.shape[0], -1)
                    # 速度概率：(batch_size, num_speed_classes)
                    speed_probs = torch.softmax(pred_target_speed, dim=-1)
                    # 拼接特权信息：动态维度
                    privileged_info = torch.cat([waypoints_flat, speed_probs], dim=-1).squeeze(0)
                    print(f"[DEBUG] Privileged info shape: {privileged_info.shape} (waypoints: {waypoints_flat.shape}, speed: {speed_probs.shape})")

            # 只在测试时获取感知模型中的交通灯状态
            red_state = False
            if not self.all_config.training:
                red_state = self.vae_model.get_traffic_light_state(rgb=image, lidar_bev=lidar)
        # if red_state:
        #     print('red light')
        # else:
        #     print('green light')
        '''感知模型可视化'''
        if self.all_config.enable_visualize and self.all_config.rank == 0:
            self.step += 1
            if self.step % 10 == 0:
                with torch.no_grad():
                    pred_semantic, pred_bev_semantic, pred_depth, pred_bounding_box, pred_future_bbs = self.vae_model.perception_forward(image, lidar)
                    pred_bounding_box = self.vae_model.convert_features_to_bb_metric(pred_bounding_box)
                    pred_future_bbs = self.vae_model.convert_features_to_bb_metric(pred_future_bbs)
                    self.vae_model.visualize_model(self.all_config.vis_save_path,
                                                   self.step,
                                                   image_np,
                                                   lidar,
                                                   pred_semantic=pred_semantic,
                                                   pred_bev_semantic=pred_bev_semantic,
                                                   pred_depth=pred_depth,
                                                   pred_bb=pred_bounding_box,
                                                   pre_future_bbs=pred_future_bbs)

        return fused_features, red_state, privileged_info

    @torch.inference_mode()
    def act(self, latent_feature, measurements, command, observation, privileged_info=None):
        """
        与环境进行交互的方法，用于采集数据
        """

        # 将新的测量向量转换为tensor
        measurements = np.array(measurements, dtype=np.float32)
        # measurements:(3,)，原本为18
        measurements = torch.from_numpy(measurements).to(self.all_config.device)

        '''PPO决策网络的前向推理'''
        with torch.no_grad():
            '''encoder网络计算'''
            steer_encoder = self.model_dict['steer_encoder_' + str(command)]
            throttle_encoder = self.model_dict['throttle_encoder_' + str(command)]
            # steer_lidar_feature、throttle_lidar_feature:(512,)
            steer_lidar_feature = steer_encoder(latent_feature).squeeze()
            throttle_lidar_feature = throttle_encoder(latent_feature).squeeze()
            # steer_ppo_feature、throttle_ppo_feature:(515,)
            steer_ppo_feature = torch.cat([steer_lidar_feature, measurements], dim=-1)
            throttle_ppo_feature = torch.cat([throttle_lidar_feature, measurements], dim=-1)

            '''actor和critic网络计算'''
            # 调用横向控制（steer）和纵向控制（throttle）PPO 网络，输出动作概率分布和状态价值。
            steer_ppo_model = self.model_dict['steer_ppo_' + str(command)]
            throttle_ppo_model = self.model_dict['throttle_ppo_' + str(command)]
            # steer_prob：（33,）steer_value:(1,)
            if privileged_info is not None and hasattr(steer_ppo_model, 'use_privileged_info') and steer_ppo_model.use_privileged_info:
                steer_prob, steer_value = steer_ppo_model(steer_ppo_feature, privileged_info)
            else:
                steer_prob, steer_value = steer_ppo_model(steer_ppo_feature)  # 获取动作概率和状态价值
            steer_action_dist = Categorical(steer_prob)
            # steer_action：（1，)
            steer_action = steer_action_dist.sample()  # 在训练过程中，执行的动作是根据动作概率分布进行采样的，因此可能训练时失败率更高。
            # steer_action_log_probs:(1,)
            steer_action_log_prob = steer_action_dist.log_prob(steer_action)  # log_prob输入的维度要么为0，要么为1，不可以为2
            # throttle_prob：（3,）throttle_value:(1,)
            if privileged_info is not None and hasattr(throttle_ppo_model, 'use_privileged_info') and throttle_ppo_model.use_privileged_info:
                throttle_prob, throttle_value = throttle_ppo_model(throttle_ppo_feature, privileged_info)
            else:
                throttle_prob, throttle_value = throttle_ppo_model(throttle_ppo_feature)
            throttle_action_dist = Categorical(throttle_prob)
            # throttle_action：（1,)
            throttle_action = throttle_action_dist.sample()

            # 测试
            if not self.all_config.training:
                steer_action = steer_prob.argmax()
                # throttle_action = throttle_prob.argmax()

                # 前方有车辆时使用动作的最大值
                if -1 < observation['obstacle'] <= 6:
                    # steer_action = steer_prob.argmax()
                    throttle_action = throttle_prob.argmax()

            # throttle_action_log_prob:(1,)
            throttle_action_log_prob = throttle_action_dist.log_prob(throttle_action)
# 返回：动作（转向 + 油门），对数概率（用于PPO更新），状态价值（用于计算优势函数）
        return [steer_action.item(), throttle_action.item()], \
               [steer_action_log_prob, throttle_action_log_prob], \
               [steer_value, throttle_value], \
                steer_lidar_feature, throttle_lidar_feature, latent_feature

    @torch.inference_mode()
    def evaluate(self, latent_feature, measurements, command, observation):
        """
            评估网络
            不同于act方法中的sample，这里使用argmax确定性动作输出
            """
        # 将新的测量向量转换为tensor
        measurements = np.array(measurements, dtype=np.float32)
        # measurements:(3,)，原本为18
        measurements = torch.from_numpy(measurements).to(self.all_config.device)

        '''PPO决策网络的前向推理'''
        with torch.no_grad():
            '''encoder网络计算'''
            steer_encoder = self.model_dict['steer_encoder_' + str(command)]
            throttle_encoder = self.model_dict['throttle_encoder_' + str(command)]
            # steer_lidar_feature、throttle_lidar_feature:(512,)
            steer_lidar_feature = steer_encoder(latent_feature).squeeze()
            throttle_lidar_feature = throttle_encoder(latent_feature).squeeze()
            # steer_ppo_feature、throttle_ppo_feature:(515,)
            steer_ppo_feature = torch.cat([steer_lidar_feature, measurements], dim=-1)
            throttle_ppo_feature = torch.cat([throttle_lidar_feature, measurements], dim=-1)

            '''actor和critic网络计算'''
            steer_ppo_model = self.model_dict['steer_ppo_' + str(command)]
            throttle_ppo_model = self.model_dict['throttle_ppo_' + str(command)]
            # steer_prob：（33,）
            steer_prob, _ = steer_ppo_model(steer_ppo_feature)  # 获取动作概率和状态价值
            # throttle_prob：（3,）
            throttle_prob, _ = throttle_ppo_model(throttle_ppo_feature)
            steer_action = steer_prob.argmax()
            throttle_action = throttle_prob.argmax()

            if observation['stop_in_junction']:
                throttle_action = torch.tensor([1]).to(self.all_config.device)
                print('路口动作覆盖')

        return [steer_action.item(), throttle_action.item()]

    def update_policy(self, steer_rollout, throttle_rollout, shared_grad_buffers, worker_switch, son_compute_done_counter, shared_model_dict):
        """
        每个子进程进行各自的损失计算和反向传播梯度计算，然后将所有子进程的梯度进行相加，之后主进程中的共享模型进行梯度下降更新参数，然后子进程中的模型获取更新后的模型参数
        """
        value_loss_list = []
        policy_loss_list = []
        ent_loss_list = []
        total_loss_list = []
        for _ in range(self.all_config.ppo_epoch):
            steer_data_generator = steer_rollout.feed_forward_generator()
            throttle_data_generator = throttle_rollout.feed_forward_generator()
            for steer_samples, throttle_samples in zip(steer_data_generator, throttle_data_generator):

                # 横向控制（steer）网络
                #解包 steer 样本数据，包含：观测、测量值、旧动作、旧 log_prob、旧价值、奖励、掩码、优势、指令。
                obs_batch, measurements, actions_batch, old_action_log_probs, old_values, rewards_batch, masks_batch, advantages_batch, commands_batch = steer_samples
                cur_values = 0  # 状态价值
                cur_action_log_probs = 0  # log形式的动作概率
                dist_entropys = 0  # 熵
                # 因为一批数据中有多种command，所以这里要遍历所有command
                for _command in range(self.all_config.command_num):
                    '''encoder模型计算'''
                    # 对当前 command 的数据，用对应 encoder 编码，拼接测量值得到完整输入。
                    steer_obs_batch = obs_batch.clone()
                    steer_measurements = measurements.clone()
                    steer_encoder_model = self.model_dict['steer_encoder_' + str(_command)]
                    steer_obs_batch = steer_encoder_model(steer_obs_batch)
                    steer_ppo_input = torch.cat([steer_obs_batch, steer_measurements], dim=-1)
                    '''actor-critic网络计算'''
                    # 前向传播得到动作概率和价值。计算当前动作的 log_prob 和分布熵。
                    steer_ppo_model = self.model_dict['steer_ppo_' + str(_command)]
                    # steer_probs:(mini_batch_size, 33) _cur_values:(mini_batch_size, 1)
                    steer_probs, _cur_values = steer_ppo_model(steer_ppo_input)
                    steer_action_dists = Categorical(steer_probs)
                    # _cur_action_log_probs:(mini_batch_size, 1)
                    _cur_action_log_probs = steer_action_dists.log_prob(actions_batch.squeeze(-1)).unsqueeze(-1)
                    # _dist_entropy:(mini_batch_size, 1)
                    _dist_entropys = steer_action_dists.entropy().view(-1, 1)
                    # _commands_batch：bool型tensor，(mini_batch_size, 1)
                    # 构建掩码 _commands_batch，只保留属于当前 command 的样本。累加对应样本的值、log_prob、熵。
                    _commands_batch = (commands_batch == _command)
                    cur_values = cur_values + _cur_values * _commands_batch
                    cur_action_log_probs = cur_action_log_probs + _cur_action_log_probs * _commands_batch
                    dist_entropys = dist_entropys + _dist_entropys * _commands_batch
                # PPO 核心：计算重要性采样比率。计算 clipped surrogate 目标，取最小值以保守更新。策略损失为负（因为要最大化期望回报）。
                ratio = torch.exp(cur_action_log_probs - old_action_log_probs)
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0 - self.all_config.clip, 1.0 + self.all_config.clip) * advantages_batch
                action_loss = -torch.min(surr1, surr2).mean()

                # 这里对value值也进行了限制。Value Clipping：防止价值函数更新过大。取 clipped 和 unclipped 损失中的最大值，保守更新。
                value_pred_clipped = old_values + (cur_values - old_values).clamp(-self.all_config.clip, self.all_config.clip)  # 把两次的差限制在了(-self.all_config.clip, self.all_config.clip)范围
                value_losses = (cur_values - rewards_batch).pow(2)  # 不使用clip的value损失
                value_losses_clipped = (value_pred_clipped - rewards_batch).pow(2)  # 使用了clip的value损失
                # todo：从value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()中去除了0.5
                value_loss = torch.max(value_losses, value_losses_clipped).mean()  # 取不使用和使用了的最大值作为最终的value损失

                # Trick：添加熵损失。鼓励探索（负号是因为要最大化熵）。
                entropy_loss = -dist_entropys.mean()

                # 纵向控制（throttle）网络
                obs_batch, measurements, actions_batch, old_action_log_probs, old_values, rewards_batch, masks_batch, advantages_batch, commands_batch = throttle_samples
                cur_values = cur_action_log_probs = dist_entropys = 0
                for _command in range(self.all_config.command_num):
                    '''encoder网络计算'''
                    throttle_obs_batch = obs_batch.clone()
                    throttle_measurements = measurements.clone()
                    throttle_encoder = self.model_dict['throttle_encoder_' + str(_command)]
                    throttle_obs_batch = throttle_encoder(throttle_obs_batch)
                    throttle_ppo_input = torch.cat([throttle_obs_batch, throttle_measurements], dim=-1)
                    '''actor-critic网络计算'''
                    throttle_ppo_model = self.model_dict['throttle_ppo_' + str(_command)]
                    # throttle_probs:(mini_batch_size, 33) _cur_values:(mini_batch_size, 1)
                    throttle_probs, _cur_values = throttle_ppo_model(throttle_ppo_input)
                    throttle_action_dists = Categorical(throttle_probs)
                    # _cur_action_log_probs:(mini_batch_size, 1)
                    _cur_action_log_probs = throttle_action_dists.log_prob(actions_batch.squeeze(-1)).unsqueeze(-1)
                    # _dist_entropys:(mini_batch_size, 1)
                    _dist_entropys = throttle_action_dists.entropy().view(-1, 1)
                    _commands_batch = (commands_batch == _command)
                    cur_values = cur_values + _cur_values * _commands_batch
                    cur_action_log_probs = cur_action_log_probs + _cur_action_log_probs * _commands_batch
                    dist_entropys = dist_entropys + _dist_entropys * _commands_batch

                ratio = torch.exp(cur_action_log_probs - old_action_log_probs)
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0 - self.all_config.clip, 1.0 + self.all_config.clip) * advantages_batch
                action_loss += -torch.min(surr1, surr2).mean()

                value_pred_clipped = old_values + (cur_values - old_values).clamp(-self.all_config.clip, self.all_config.clip)
                value_losses = (cur_values - rewards_batch).pow(2)
                value_losses_clipped = (value_pred_clipped - rewards_batch).pow(2)
                # todo：从value_loss += 0.5 * torch.max(value_losses, value_losses_clipped).mean()中去除了0.5
                value_loss += torch.max(value_losses, value_losses_clipped).mean()

                entropy_loss += -dist_entropys.mean()

                # 各个损失函数加权
                value_loss = value_loss * self.all_config.value_coeff  # 0.5
                action_loss = action_loss * self.all_config.actor_coeff  # 1.0
                ent_loss = entropy_loss * self.all_config.ent_coeff  # 0.01

                # 总损失函数= 价值损失 + 策略损失 + 熵损失。
                total_loss = value_loss + action_loss + ent_loss

                # 记录每次迭代的损失值
                value_loss_list.append(value_loss.item())
                policy_loss_list.append(action_loss.item())
                ent_loss_list.append(ent_loss.item())
                total_loss_list.append(total_loss.item())

                # 将该进程模型字典中的模型梯度清零，模型参数中的梯度需要手动清零
                for model_name in self.model_dict:
                    model = self.model_dict[model_name]
                    model.zero_grad()

                # 反向传播计算梯度
                total_loss.backward()

                # 四个进程的梯度在共享梯度中进行相加
                shared_grad_buffers.add_gradient(self.model_dict)

                # 等待所有的进程都完成了反向传播的梯度计算，然后主进程完成了梯度下降（参数更新）
                signal_init = worker_switch.get()  # 先获取当前的开关状态
                son_compute_done_counter.increment()  # 该子进程完成了一次梯度计算，计数加一
                st_time = time.time()
                while worker_switch.get() == signal_init:  # 更待
                    last_time = time.time() - st_time  # 秒数
                    if last_time >= 300:
                        st_time = time.time()
                        print('timeout in {}, counter is {} '.format(self.all_config.rank, son_compute_done_counter.get()))
                    continue

                # 更新该进程私有的模型参数（将共享模型字典中的模型参数给该进程私有的模型字典中的模型）
                self.update_model(shared_model_dict)

        # 计算该episode的损失的平均值
        value_loss = np.array(value_loss_list).mean()
        policy_loss = np.array(policy_loss_list).mean()
        ent_loss = np.array(ent_loss_list).mean()
        total_loss = np.array(total_loss_list).mean()

        return value_loss, policy_loss, ent_loss, total_loss

    def update_model(self, shared_model_dict):
        """
        更新模型参数-将共享模型字典里的模型参数赋给这里模型字典里面的模型
        """
        for model_name in self.model_dict:
            model = self.model_dict[model_name]  # 私有的模型字典
            shared_model = shared_model_dict[model_name]  # 共享的模型字典
            model.load_state_dict(shared_model.state_dict())

    def save_snapshot(self, model_path, best_reward=None, episode=None):
        """
        保存参数到模型文件中
        """
        model_dict = {}
        if best_reward:
            model_dict['best_reward'] = torch.tensor(best_reward)
        if episode:
            model_dict['episode'] = episode
        for _command in range(self.all_config.command_num):
            model_name = 'steer_encoder_' + str(_command)
            model_dict[model_name] = self.model_dict[model_name].state_dict()

            model_name = 'throttle_encoder_' + str(_command)
            model_dict[model_name] = self.model_dict[model_name].state_dict()

            model_name = 'throttle_ppo_' + str(_command)
            model_dict[model_name] = self.model_dict[model_name].state_dict()

            model_name = 'steer_ppo_' + str(_command)
            model_dict[model_name] = self.model_dict[model_name].state_dict()

        torch.save(model_dict, model_path)

    def load_snapshot(self, model_path):
        """
        从模型文件中加载模型参数
        """
        try:
            model_dict = torch.load(model_path, map_location=self.all_config.device)
            if 'best_reward' in model_dict:
                del model_dict['best_reward']
            if 'episode' in model_dict:
                del model_dict['episode']
            for name in model_dict:
                self.model_dict[name].load_state_dict(model_dict[name])
        except Exception as e:
            raise ImportError('load snapshot error due to {}'.format(e))

    def load_best_snapshot(self, left_model_path, right_model_path, straight_model_path, follow_model_path):
        """
        从每个命令的模型文件中加载各自的模型参数
        """
        try:
            # 加载左转部分模型参数
            if left_model_path is not None:
                model_dict = torch.load(left_model_path, map_location=self.all_config.device)
                if 'best_reward' in model_dict:
                    del model_dict['best_reward']
                for name in model_dict:
                    command = int(name[-1])
                    if command == 0:
                        self.model_dict[name].load_state_dict(model_dict[name])

            # 加载右转部分模型参数
            if right_model_path is not None:
                model_dict = torch.load(right_model_path, map_location=self.all_config.device)
                if 'best_reward' in model_dict:
                    del model_dict['best_reward']
                for name in model_dict:
                    command = int(name[-1])
                    if command == 1:
                        self.model_dict[name].load_state_dict(model_dict[name])

            # 加载直行部分模型参数
            if straight_model_path is not None:
                model_dict = torch.load(straight_model_path, map_location=self.all_config.device)
                if 'best_reward' in model_dict:
                    del model_dict['best_reward']
                for name in model_dict:
                    command = int(name[-1])
                    if command == 2:
                        self.model_dict[name].load_state_dict(model_dict[name])

            # 加载沿道路行驶部分模型参数
            if follow_model_path is not None:
                model_dict = torch.load(follow_model_path, map_location=self.all_config.device)
                if 'best_reward' in model_dict:
                    del model_dict['best_reward']
                for name in model_dict:
                    command = int(name[-1])
                    if command == 3:
                        self.model_dict[name].load_state_dict(model_dict[name])
        except Exception as e:
            raise ImportError('load snapshot error due to {}'.format(e))