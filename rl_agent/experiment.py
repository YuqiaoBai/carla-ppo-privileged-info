#!/usr/bin/env python

"""
实验类，包含状态空间、动作空间和奖励函数的设置方法。
"""

import random
import carla
import numpy as np
import math
import cv2
import copy
from collections import deque
from copy import deepcopy

# 卡尔曼滤波部分
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.traffic_events import TrafficEventType
from agents.navigation.local_planner import RoadOption

from utils.logger import logger


class Experiment:
    def __init__(self, config, core):
        self.config = config
        self.core = core

        self.begin = True
        # self.begin_flag = True  # 启动奖励函数用
        # self.obs_begin = True  # lidar初始化用
        self.event_num = np.zeros(7)  # 记录事件的数量
        # self.last_event_timestamp = 0  # 记录上一次的步数
        self.num = 0
        self.dis_list = []
        self.last_dis = 0
        self.traffic_light_num = 0
        self.overspeed_num = 0
        # self.history_measurements = []
        self.degree_num = 0

        # GPS数据的卡尔曼滤波初始化
        self.points = MerweScaledSigmaPoints(n=4, alpha=0.00001, beta=2, kappa=0, subtract=residual_state_x)
        self.ukf = UKF(dim_x=4,
                       dim_z=4,
                       fx=bicycle_model_forward,
                       hx=measurement_function_hx,
                       dt=1.0 / self.config.frame_rate,
                       points=self.points,
                       x_mean_fn=state_mean,
                       z_mean_fn=measurement_mean,
                       residual_x=residual_state_x,
                       residual_z=residual_measurement_h)
        # State noise, same as measurement because we initialize with the first measurement later
        self.ukf.P = np.diag([0.5, 0.5, 0.000001, 0.000001])
        # Measurement noise
        self.ukf.R = np.diag([0.5, 0.5, 0.000000000000001, 0.000000000000001])
        self.ukf.Q = np.diag([0.0001, 0.0001, 0.001, 0.001])  # Model noise
        # Used to set the filter state equal the first measurement
        self.filter_initialized = False

        # 单帧激光雷达用
        self.state_log = deque(maxlen=2)  # 只保留最近2帧
        self.lidar_buffer = deque(maxlen=1)  # 只保留最新一帧
        # self.lidar_last = None

        self.braked = False  # 已经刹车标志
        self.last_obstacle = False  # 前方是否有障碍物标志
        self.stop_step = 0  # 停车时的step
        self.appear_step = 0  # 出现车时的step

    def reset_experiment(self):
        """
        重置实验参数
        """
        self.begin = True
        # self.begin_flag = True
        # self.obs_begin = True
        self.event_num = np.zeros(7)
        # self.last_event_timestamp = 0
        self.num = 0
        self.dis_list = []
        self.last_dis = 0
        self.traffic_light_num = 0
        self.overspeed_num = 0
        self.filter_initialized = False
        # self.state_log = deque(maxlen=self.config.lidar_seq_len * self.config.data_save_freq)
        self.state_log = deque(maxlen=2)  # 只保留最近2帧
        self.lidar_buffer = deque(maxlen=1)  # 只保留最新一帧
        # self.lidar_buffer = deque(maxlen=self.config.lidar_seq_len * self.config.data_save_freq)
        # self.lidar_last = None
        self.degree_num = 0
        self.braked = False
        self.last_obstacle = False
        self.stop_step = 0
        self.appear_step = 0

    def get_observation(self, step, sensor_data, control=(0, 0, 1)):
        """
        处理传感器数据，将传感器数据转换为观测量
        """
        '''速度'''
        speed = sensor_data['speed'][1]['speed']  # 速度信息
        if np.isnan(speed) or speed < 0:
            speed = 0
        # if self.config.rank == 0:
        #     print(speed)

        '''罗盘数据, 与北方的偏差，以弧度为单位（与下面的imu[3]不同），该数据仅用于卡尔曼滤波'''
        compass = self._preprocess_compass(sensor_data['imu'][1][-1])  # 将罗盘转换为carla坐标系中的数据
        # if self.config.rank == 0:
        #     print(180 * compass / np.pi)

        '''仅包含经纬度的gps数据，这里进行卡尔曼gps滤波,滤波之后虽然还是会有误差，但是更偏向于正确值，gps已经转移到carla坐标系下'''
        # exact_location = CarlaDataProvider.get_location(self.core.ego_vehicle)
        gps_pos = self.core._waypoint_planner.convert_gps_to_carla(sensor_data['gps'][1][:2])  # gps位置，并将GPS数据转换为CARLA坐标系的数据
        if not self.filter_initialized:
            self.ukf.x = np.array([gps_pos[0], gps_pos[1], normalize_angle(compass), speed])
            self.filter_initialized = True
        self.ukf.predict(steer=control[0], throttle=control[1], brake=control[2])
        self.ukf.update(np.array([gps_pos[0], gps_pos[1], normalize_angle(compass), speed]))
        filtered_state = self.ukf.x
        gps = filtered_state[0:2]
        # if self.config.rank == 0:
        #   print(gps_pos, gps, exact_location)
        self.state_log.append(filtered_state)  # 保存每一步的gps数据

        '''lidar'''
        # 第一次进入则只收集半帧lidar数据，无法进行拼接
        lidar = self._lidar_to_ego_coordinate(sensor_data['lidar'])  # 将雷达点云数据转换为以自我车辆为坐标系的点云
        self.lidar_buffer.append(lidar)
        # if self.obs_begin:
        #   lidar = self._lidar_to_ego_coordinate(sensor_data['lidar'])  # 将雷达点云数据转换为以自我车辆为坐标系的点云
        #   self.lidar_last = deepcopy(lidar)
        #   self.obs_begin = False
        #   return None
        # # 不是第一次进入，则每次都进行lidar数据拼接，并将拼接好的full_lidar数据放入buffer中
        # lidar = self._lidar_to_ego_coordinate(sensor_data['lidar'])  # 将雷达点云数据转换为以自我车辆为坐标系的点云
        # 当前的汽车位置
        # ego_x = self.state_log[-1][0]
        # ego_y = self.state_log[-1][1]
        # ego_theta = self.state_log[-1][2]
        # 车辆的上一位置
        # ego_x_last = self.state_log[-2][0]
        # ego_y_last = self.state_log[-2][1]
        # ego_theta_last = self.state_log[-2][2]
        # 将上一个激光雷达转换到当前坐标系中
        # lidar_last = self._align_lidar(self.lidar_last, ego_x_last, ego_y_last, ego_theta_last, ego_x, ego_y, ego_theta)
        # lidar_full = np.concatenate((lidar, lidar_last), axis=0)
        # self.lidar_buffer.append(lidar_full)
        # self.lidar_last = deepcopy(lidar)
        # 单帧不需要，收集lidar数据直到buffer满
        # if len(self.lidar_buffer) < 2:
        #     return None

        # 其他数据只在step=动作执行次数-1时进行收集数据，并且只在step=动作执行次数-1时返回tick_data
        if step == self.config.action_exe_step - 1:
            '''新的交通事件，用于计算回报(作为回合终止条件)'''
            node_cnt = 0  # 指标节点的id
            new_event_list = []  # 记录新事件的列表
            # 遍历所有的指标节点
            for node in self.core.scenario.get_criteria():
                if node.list_traffic_events:
                    event_cnt = 0
                    # 遍历该节点的list_traffic_events列表，这是用于记录交通事件的列表
                    for event in node.list_traffic_events:
                        event_cnt += 1
                        # 如果指标节点的事件个数多于event_num中的数值，则视为新事件；因为指标节点记录所有的事件，这里只要新的事件
                        if event_cnt > self.event_num[node_cnt]:
                            new_event_list.append(event)
                            self.event_num[node_cnt] += 1
                node_cnt += 1

            '''rgb图像'''
            rgb = sensor_data['rgb'][1][:, :, :3]  # BGR
            _, compressed_rgb = cv2.imencode('.jpg', rgb)  # 将图像数据压缩为jpg
            rgb = cv2.imdecode(compressed_rgb, cv2.IMREAD_UNCHANGED)  # 将图像数据进行解码
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # 将BRG颜色空间转换为RGB颜色空间，carla中返回的图像是BGRA格式，同时cv2中也是用的BGR格式，但是Resnet使用RGB
            rgb = rgb.transpose(2, 0, 1)  # 转换通道顺序，opencv的通道数在最后面，torch的通道数在最前面，将通道的维度提前，来适配torch的形状（batchsize，channel，height，宽）

            '''获取世界坐标形式的x，y，z，yaw(carla坐标系）'''
            imu = [sensor_data['imu'][1][0], sensor_data['imu'][1][1], sensor_data['imu'][1][2], sensor_data['imu'][1][3]]

            '''忽略一部分障碍物传感器探测到的动态物体，障碍物传感器只探测动态物体，即只探测车辆、行人，障碍物传感器用于计算回报'''
            '''1. 忽略车辆前方对向车辆中的车辆。2. 忽略路口处走向不一致的车辆'''
            self.ego_vehicle_road_point = CarlaDataProvider.get_map().get_waypoint(CarlaDataProvider.get_location(self.core.ego_vehicle),
                                                                                               lane_type=carla.LaneType.Driving,
                                                                                               project_to_road=True)  # 返回最近位置车道中心的路点
            # 获取角度并将角度限制在0到180度之间
            self.wp_yaw = self.ego_vehicle_road_point.transform.rotation.yaw
            if self.wp_yaw < 0 or self.wp_yaw == -0:
                self.wp_yaw = 360 + self.wp_yaw

            self.in_four_corner = 0
            if not self.ego_vehicle_road_point.is_junction and 0.5 < self.wp_yaw % 90 < 89.5:
                self.in_four_corner = 1

            obstacle_data = sensor_data['obstacle']
            obstacle_distance = -1
            stop_in_junction = 0
            self.actor_speed = -1
            if obstacle_data[0] > -1:  # 存在障碍物
                obstacle_distance = obstacle_data[1][0]  # 获取障碍物距离
                actor = obstacle_data[1][1]  # 获取障碍物
                self.actor_speed = CarlaDataProvider.get_velocity(actor)  # 障碍物的速度
                ego_vehicle_point = CarlaDataProvider.get_map().get_waypoint(CarlaDataProvider.get_location(self.core.ego_vehicle),
                                                                                         project_to_road=False)  # 返回车辆的具体位置的路点，没有则返回None
                # self.ego_vehicle_road_point = CarlaDataProvider.get_map().get_waypoint(CarlaDataProvider.get_location(self.core.ego_vehicle),
                #                                                                               lane_type=carla.LaneType.Driving,
                #                                                                               project_to_road=True)  # 返回最近位置车道中心的路点
                if ego_vehicle_point:
                    ego_vehicle_lane_id = ego_vehicle_point.lane_id
                    ego_vehicle_road_id = self.ego_vehicle_road_point.road_id
                else:
                    ego_vehicle_lane_id = -100
                    ego_vehicle_road_id = -100

                other_vehicle_point = CarlaDataProvider.get_map().get_waypoint(CarlaDataProvider.get_location(actor),
                                                                                           project_to_road=False)  # 障碍物的具体路点
                other_vehicle_road_point = CarlaDataProvider.get_map().get_waypoint(CarlaDataProvider.get_location(actor),
                                                                                                lane_type=carla.LaneType.Driving,
                                                                                                project_to_road=True)  # 障碍物附近的路点
                if other_vehicle_point:
                    other_vehicle_lane_id = other_vehicle_point.lane_id
                    other_vehicle_road_id = other_vehicle_road_point.road_id
                else:
                    other_vehicle_lane_id = -101
                    other_vehicle_road_id = -101

                # 位于同一道路但位于不同一车道则忽略，即非十字路口忽略对向车道中的来车
                if ego_vehicle_lane_id != other_vehicle_lane_id and ego_vehicle_road_id == other_vehicle_road_id:
                    obstacle_distance = -1
                # 忽略路口处航向不同的车辆
                else:
                    transforms = CarlaDataProvider.get_transform(actor)  # 障碍物的transform
                    # actor_speed = CarlaDataProvider.get_velocity(actor)  # 障碍物的速度
                    vehicle_theta = abs(transforms.rotation.yaw - sensor_data['imu'][1][3])  # 两个车辆之间的角度
                    if vehicle_theta > 180:
                        vehicle_theta = 360 - vehicle_theta
                    # if vehicle_theta > 90 and actor_speed < 0.1 and 'vehicle' in actor.type_id:
                    # 除了自行车外，大于85度就将距离设为-1
                    if vehicle_theta > 85 and 'diamondback.century' not in actor.type_id:  # if not self.config.training else True):
                        obstacle_distance = -1
                    # 去除路边行人的干扰
                    if 'walker' in actor.type_id:
                        obstacle_distance = -1
                    if vehicle_theta < 60 and 'vehicle' in actor.type_id and self.ego_vehicle_road_point.is_junction and -1 < obstacle_distance <= 7:
                        stop_in_junction = 1
            # if self.config.rank == 0:
            #     print(obstacle_distance)

            tick_data = {
                'rgb': rgb,
                'gps': gps,
                'speed': speed,
                'imu': imu,
                'obstacle': obstacle_distance,
                'new_event_list': new_event_list,
                'stop_in_junction': stop_in_junction,
                'in_four_corner': self.in_four_corner,
            }

            return tick_data
        else:
            return None

    def get_state(self, tick_data):
        """
        将观测量转换为网络使用的状态量
        状态量：1. command、 2.  rgb、3. measurements、4. lidar
        """
        states = {}

        # 获取下一个路点的命令
        near_node, near_command, nearly_tp = self.core._waypoint_planner.run_step(tick_data['gps'])
        self.near_command = near_command
        states['command'] = int(near_command.value) - 1
        # if self.config.rank == 0:
        #     print(self.near_command)

        # 计算路线偏差距离和偏差角度, 发现路线偏差距离误差较大（波动较大），取连续三帧的数据求平均
        dis, degree, distance_flag = self._calculate_route_distance_degree(tick_data['imu'], tick_data['gps'], nearly_tp)
        # 保存5次的距离
        if self.begin is True:
            self.dis_list = [dis] * 5
        else:
            while len(self.dis_list) >= 5:
                del self.dis_list[0]
            self.dis_list.append(dis)
        # gps形式的偏差距离取三次的平均值，location形式的距离不取平均
        if distance_flag:
            dis = sum(self.dis_list) / len(self.dis_list)
        # 防止两次的距离差太大
        if abs(dis - self.last_dis) > 0.5:
            dis = (dis + self.last_dis) / 2
        self.last_dis = dis
        # if self.config.rank == 0:
        #     print(dis, degree)

        # 计算测量值,并进行归一化操作
        # speed: vehicle speed, dis: distance from vehicle to route, degree: degree between vehicle and route
        last_measurements = [tick_data['speed'] / (self.config.turn_max_speed if (self.ego_vehicle_road_point.is_junction or self.in_four_corner) else self.config.max_speed), dis / self.config.max_distance,
                                          degree / self.config.max_degree]

        # todo：新的measurements使用当前帧的
        # 测量数据：(3,)
        states['measurements'] = np.array(last_measurements, dtype=np.float32)
        # if self.begin is True:
        #     self.history_measurements = [copy.deepcopy(last_measurements)] * 6
        #     states['measurements'] = np.concatenate(self.history_measurements)
        # else:
        #     while len(self.history_measurements) >= 6:
        #         del self.history_measurements[0]
        #     self.history_measurements.append(copy.deepcopy(last_measurements))
        #     states['measurements'] = np.concatenate(self.history_measurements)
        # print('measurement', states['measurements'].shape)

        # 当前帧的RGB图像数据
        # (3, 256, 1024)
        states['rgb'] = np.array(copy.deepcopy(tick_data['rgb']))
        # print('rgb', states['rgb'].shape)

        # lidar BEV数据：(6, 256, 256)
        # 体素化激光雷达和叠加时间帧，产生最终的网络输入
        # ego_x = self.state_log[-1][0]  # 这个是当前的车辆坐标
        # ego_y = self.state_log[-1][1]
        # ego_theta = self.state_log[-1][2]
        lidar_point_cloud = copy.deepcopy(self.lidar_buffer[-1])
        # curr_x = self.state_log[-1][0]
        # curr_y = self.state_log[-1][1]
        # curr_theta = self.state_log[-1][2]
        # lidar_point_cloud = self._align_lidar(lidar_point_cloud, curr_x, curr_y, curr_theta, ego_x, ego_y, ego_theta)
        lidar_histogram = self._lidar_to_histogram_features(lidar_point_cloud, use_ground_plane=False)
        states['lidar'] = lidar_histogram
        # lidar_bev = []
        # for i in self.lidar_indices:
        #     lidar_point_cloud = copy.deepcopy(self.lidar_buffer[i])  # 获取360度的雷达点云数据（自我车辆坐标系下）
        #     # 收集到激光雷达时汽车的位置
        #     curr_x = self.state_log[i][0]
        #     curr_y = self.state_log[i][1]
        #     curr_theta = self.state_log[i][2]
        #     # 将多帧的激光雷达数据都对齐在当前自我车辆坐标系下
        #     lidar_point_cloud = self._align_lidar(lidar_point_cloud, curr_x, curr_y, curr_theta, ego_x, ego_y, ego_theta)
        #     # 将雷达数据转换为直方图
        #     lidar_histogram = self._lidar_to_histogram_features(lidar_point_cloud, use_ground_plane=False)
        #     lidar_bev.append(lidar_histogram)
        # lidar_bev = np.concatenate(lidar_bev, axis=0)  # 将多帧的雷达直方图concat在一起，输出的维度(c,h,w)
        # states['lidar'] = lidar_bev
        # print("Lidar BEV shape:", states['lidar'].shape)

        return states, dis, degree

    def compute_reward(self, tick_data, dis, degree, step, action_coverage):
        """
        传入一帧的观测，计算奖励和done标志
        因为计算奖励和done是同时的，所以之后我可以在这一个函数中同时实现这两个功能
        """
        throttle_event_reward = 0  # 纵向事件回报
        steer_event_reward = 0  # 横向事件回报
        done = 0
        throttle_done = 0
        steer_done = 0
        error_message = ""

        # wp_yaw = self.ego_vehicle_road_point.transform.rotation.yaw
        # if wp_yaw < 0 or wp_yaw == -0:
        #     wp_yaw = 360 + wp_yaw

        # ================= event_reward =====================
        if self.begin is False:
            for event in tick_data['new_event_list']:
                # 碰撞静态物体
                if event.get_type() == TrafficEventType.COLLISION_STATIC:
                    error_message = "collision static"
                    steer_event_reward -= 50  # 1
                    steer_done = 1
                    done = 1
                # 碰撞行人或车辆
                elif event.get_type() == TrafficEventType.COLLISION_PEDESTRIAN or event.get_type() == TrafficEventType.COLLISION_VEHICLE:
                    if event.get_type() == TrafficEventType.COLLISION_PEDESTRIAN:
                        error_message = "collision pedestrians!"
                    else:
                        error_message = "collision vehicles!"
                    throttle_event_reward -= 50  # 1
                    throttle_done = 1
                    done = 1
                # 车辆锁住
                elif event.get_type() == TrafficEventType.VEHICLE_BLOCKED:
                    error_message = "leaderboard vehicle blocked"
                    done = 1
                    throttle_done = 1
                    throttle_event_reward -= 50  # 1
                # 路线偏差
                elif event.get_type() == TrafficEventType.ROUTE_DEVIATION:
                    error_message = "route deviation"
                    done = 1
                    steer_event_reward -= 50  # 1
                    steer_done = 1
                # 路线完成
                elif event.get_type() == TrafficEventType.ROUTE_COMPLETED:
                    error_message = "success"
                    # steer_done = 1
                    # throttle_done = 1
                    # steer_event_reward += 20  # 5
                    # throttle_event_reward += 20  # 5
                    done = 1
                # 另一个路线完成，这个可能用不到
                elif event.get_type() == TrafficEventType.ROUTE_COMPLETION:
                    error_message = "route_finish"
                    done = 1
                # 跑出车道,观察到测试时town02的路口8处常常OUTSIDE_ROUTE_LANES_INFRACTION判断出错（无论怎样都出错），所以加了一个限制条件，因为道路宽4米，中心点大于2就出错
                elif event.get_type() == TrafficEventType.OUTSIDE_ROUTE_LANES_INFRACTION and (dis > 2 if not self.config.training else True):
                    error_message = "outside route!"
                    done = 1
                    steer_event_reward -= 50  # 1
                    steer_done = 1
        else:
            self.begin = False

        # 测试使用，防止一直停在那卡死
        if step > 9000 and not self.config.training:
            error_message = "timeout"
            steer_done = 1
            throttle_done = 1
            steer_event_reward -= 200  # 5
            throttle_event_reward -= 200  # 5
            done = 1

        # =======连续50帧偏离大于2.米的时候，结束。距离大于2米，且速度大于1的时候才算。因为有时行驶到人行道上时但没有停止。使用连续10次避免噪声。=======
        if dis > 2. and self.config.training:  # not self.ego_vehicle_road_point.is_junction and
            steer_event_reward -= 4
            self.num += 1
            if self.num > 50:
                error_message = "distance large!"
                steer_event_reward -= 50
                steer_done = 1
                done = 1
        else:
            self.num = 0

        # ==============启动奖励==============
        # 让车辆在停止后学会启动,让车辆赶紧启动起来过去; 前方没有障碍物不能无故停车【对应无车的情况】、前方车辆的距离大于17米时速度不能小于2【对应第一次遇到前方停车的情况】、前方车辆速度大于1（即前方车辆启动了）且距离前方车辆大于8米时我车该启动了速度不能小于0.1【对应堵车的情况】
        if ((tick_data['obstacle'] == -1 and tick_data['speed'] < 1.) or (tick_data['obstacle'] > 11 and tick_data['speed'] < 0.5) or (self.actor_speed > 1 and tick_data['obstacle'] > 8 and tick_data['speed'] < 0.1)) and action_coverage and self.config.training:
            # if not self.begin_flag:
            throttle_event_reward -= 4
            self.traffic_light_num += 1
            if self.traffic_light_num > 200:
                throttle_event_reward -= 50
                error_message = "Startup failure!"
                throttle_done = 1
                done = 1
        else:
            self.traffic_light_num = 0
            # self.begin_flag = False

        # ==============当角度大于60度时==============
        if degree > 60 and self.config.training:
            steer_event_reward -= 4
            self.degree_num += 1
            if self.degree_num > 50 or degree > 170:
                error_message = "Angle is too large!"
                steer_event_reward -= 50
                steer_done = 1
                done = 1
            else:
                self.degree_num = 0

        # *****************上面都是稀疏奖励，下面是稠密奖励************************

        # ================= speed_reward: 0-1 =====================
        # 不同位置的目标速度、最小速度和最大速度
        if self.ego_vehicle_road_point.is_junction or self.in_four_corner:
            target_speed = self.config.turn_target_speed
            min_speed = self.config.turn_min_speed
            max_speed = self.config.turn_max_speed
        else:
            target_speed = self.config.target_speed
            min_speed = self.config.min_speed
            max_speed = self.config.max_speed
        range_speed = 1.5  # 1.5
        # 当检测到障碍物时修改目标速度
        detect_obstacle = tick_data['obstacle'] > -1 and tick_data['obstacle'] < 23
        if detect_obstacle:
            # self.last_event_timestamp = step
            # 小于8米的目标速度
            if tick_data['obstacle'] < 5:
                target_speed = 0.
                range_speed = 0.5  # 0.15太小了，车辆得到的奖励一直是负的，学不会，调大些试试。
            # 大于8米的目标速度（8-23米）
            else:
                target_speed = (tick_data['obstacle'] - 5) / 3
                if tick_data['obstacle'] > 17:
                    range_speed = 1.5  # 1.5
                elif tick_data['obstacle'] > 13:
                    range_speed = 1.  # 1.
                else:
                    range_speed = 0.5  # 0.5

        # 所有地方的速度奖励进行统一，速度奖励只使用目标速度
        speed_reward = 4 * max(0, (1 - abs(tick_data['speed'] - target_speed) / range_speed))
        # 添加前方5米有车，但速度较大的惩罚
        if -1 < tick_data['obstacle'] < 5 and tick_data['speed'] > 0.2:
            speed_reward -= 4

        # ==============超速惩罚，当车辆速度大于目标速度加2时，惩罚超速，因为超速容易造成碰撞==============
        if tick_data['speed'] > target_speed + 2 and self.config.training:  # self.config.max_speed
            throttle_event_reward -= 4
            self.overspeed_num += 1
            if self.overspeed_num >= 100:
                throttle_event_reward -= 50  # 1
                throttle_done = 1
                error_message = 'exceed speed'
                done = 1
        else:
            self.overspeed_num = 0

        # ================= degree_reward: 0-1 =====================
        # if self.near_command != RoadOption.LANEFOLLOW:
        if self.ego_vehicle_road_point.is_junction:
            degree_max = self.config.max_degree  # + 2.5
        else:
            degree_max = self.config.max_degree
        # 角度小于最大角度时进行奖励，只有当车辆行走的过程中计算
        if tick_data['speed'] > 0.1:
            degree_reward = 2.0 * max(0.0, 1 - degree / degree_max)
        else:
            degree_reward = 0
        # 当在四个角时，使用独立的奖励函数,也是在行走的过程中计算奖励
        if self.in_four_corner and tick_data['speed'] > 0.1:
            degree_reward = (-0.25) * degree
        # 角度大于最大的角度时进行惩罚，只有当车辆行走的过程中计算
        if tick_data['speed'] > 0.1 and degree > degree_max:
            degree_reward -= 0.25 * degree

        # # ================ distance_reward: 0 ~ 1 ============================
        # if self.near_command != RoadOption.LANEFOLLOW:
        if self.ego_vehicle_road_point.is_junction:
            D_max = self.config.max_distance   # + 0.3  # 增大容忍度
        else:
            D_max = self.config.max_distance
        # 当在最大距离内的时候进行奖励，只有当车辆在行走的过程中计算
        if tick_data['speed'] > 0.1:
            deviation_reward = 4 * max(0.0, 1.0 - dis / D_max)
        else:
            deviation_reward = 0
        # 当在四个角时，偏移奖励为负的2倍距离，使用独立的奖励函数。
        if self.in_four_corner and tick_data['speed'] > 0.1:
            deviation_reward = (-2) * dis
        # 当大于最大距离时进行惩罚，只有当车辆在行走的过程中计算
        if tick_data['speed'] > 0.1 and dis > D_max:
            deviation_reward -= 2 * dis

        # ================ angular_velocity_reward: 0 ~ 1 ============================
        # 当不在路口，也就是沿道路行驶时, （并且不在四个角时），和直行时，需要考虑角速度
        angular_velocity_reward = 0
        if (not self.ego_vehicle_road_point.is_junction and not (0.5 < self.wp_yaw % 90 < 89.5)) or self.near_command == RoadOption.STRAIGHT:
            angular_velocity = self.core.ego_vehicle.get_angular_velocity()
            vehicle_transform = self.core.ego_vehicle.get_transform()
            yaw = np.deg2rad(vehicle_transform.rotation.yaw)
            pitch = np.deg2rad(vehicle_transform.rotation.pitch)

            rotation_matrix = carla.Transform(
                location=vehicle_transform.location,
                rotation=carla.Rotation(yaw=np.rad2deg(-yaw), pitch=np.rad2deg(-pitch), roll=0)
            ).get_inverse_matrix()

            angular_velocity_np = np.array([angular_velocity.x, angular_velocity.y, angular_velocity.z, 0.0])
            angular_velocity_vehicle = np.matmul(rotation_matrix, angular_velocity_np)
            if tick_data['speed'] > 0.1:
                angular_velocity_reward = 2.0 * max(0.0, 1 - abs(angular_velocity_vehicle[2]) / self.config.max_angular_velocity)
            else:
                angular_velocity_reward = 0
            # 惩罚stright的角速度过大，当角速度大于20时进行惩罚。
            if tick_data['speed'] > 0.1 and abs(angular_velocity_vehicle[2]) > 20 and self.near_command == RoadOption.STRAIGHT:
                angular_velocity_reward -= 0.1 * abs(angular_velocity_vehicle[2])
            # if self.config.rank == 2:
            #     print(angular_velocity_vehicle[2], angular_velocity_reward)

        # 汇总奖励
        throttle_reward = speed_reward + throttle_event_reward
        steer_reward = (deviation_reward + degree_reward) / 2 + steer_event_reward + angular_velocity_reward

        # 如果场景结束，则记录路线完成率
        if done:
            self.core.record_route_completion_rate(error_message)

        # 转向或者纵向导致的done
        info = {'action_done': [steer_done, throttle_done]}

        return [steer_reward, throttle_reward], done, info

    def compute_action(self, discrete_action, test, red_state):
        """
        给定离散动作,数据类型为int64，返回[steer, throttle, brake]的连续动作
        """
        if not test:
            steer = self.config.STEER_CONTROL[discrete_action[0]]
            throttle, brake = self.config.THROTTLE_CONTROL[discrete_action[1]]
        else:
            steer_list = [self.config.STEER_CONTROL[action[0]] for action in discrete_action]
            steer = sum(steer_list) / len(steer_list)
            throttle_list = [self.config.THROTTLE_CONTROL[action[1]][0] for action in discrete_action]
            throttle = sum(throttle_list) / len(throttle_list)
            brake_list = [self.config.THROTTLE_CONTROL[action[1]][1] for action in discrete_action]
            brake = sum(brake_list) / len(brake_list)

        # 训练的时候环境检测到红灯进行刹车，测试的时候感知模型感知到红灯则进行刹车
        if (self.core.ego_vehicle.get_traffic_light_state() != carla.TrafficLightState.Green and self.config.traffic_light_signal and self.config.training) or (not self.config.training and red_state and self.config.traffic_light_signal):
            action = [steer, 0, 1]
            action_coverage = 0
        else:
            action = [steer, throttle, brake]
            action_coverage = 1
        return action, action_coverage

    def env_check(self, tick_data):
        _, _, nearly_tp = self.core._waypoint_planner.run_step(tick_data['gps'])
        dis, degree, _ = self._calculate_route_distance_degree(tick_data['imu'], tick_data['gps'], nearly_tp)
        if dis > 2.0 or degree > 30:
            skip_episode = True
        else:
            skip_episode = False

        return skip_episode

    def calculate_active_brake_index(self, tick_data, step):
        # 如果速度为0，且前方有车，计算到前车的距离,并计算刹车持续时间
        # 注意：只有在刹车成功时才记录
        if not self.braked and tick_data['speed'] < 0.2 and -1 < tick_data['obstacle'] < 20:
            self.braked = True
            self.stop_step = step
            continue_step = self.stop_step - self.appear_step
            logger.log('distance ahead:{:.2f}, continue_step:{}.'.format(tick_data['obstacle'], continue_step))

        # 记录第一次出现车辆的step
        if not self.last_obstacle and 1 < tick_data['obstacle']:
            self.last_obstacle = True
            self.appear_step = step

    def _calculate_route_distance_degree(self, imu, pos, nearly_tp):
        """
        nearly_tp为距离车辆最近的路径点的列表，具有两个路点，为GPS格式\
        pos为gps，经过了卡尔曼滤波
        这样结合自我车辆的位置就可以计算偏差距离和偏差角度了
        """
        '''计算自车到路线的偏差距离,点到直线的距离'''
        # GPS形式的有误差的偏差距离，使用经过了卡尔曼滤波后的gps数据
        if type(nearly_tp[0]) == np.ndarray:
            gps_distance = abs(
                ((nearly_tp[0][1] - nearly_tp[1][1]) * (pos[0] - nearly_tp[1][0]) - (
                        nearly_tp[0][0] - nearly_tp[1][0]) * (
                         pos[1] - nearly_tp[1][1])) / (math.sqrt(
                    (nearly_tp[0][1] - nearly_tp[1][1]) ** 2 + (nearly_tp[0][0] - nearly_tp[1][0]) ** 2) + 1e-8))
        else:
            gps_distance = random.uniform(0, 1.0)
        if gps_distance == np.inf or np.isnan(gps_distance):
            gps_distance = random.uniform(0, 1.0)

        # location形式的没有误差的偏差距离
        ego_location = self.core.ego_vehicle.get_location()  # 自我车辆的位置
        center_wp0 = self.ego_vehicle_road_point.transform.location  # 距离最近的航路点位置
        center_wp1 = self.ego_vehicle_road_point.next(1)[0].transform.location  # 1米外的下一个航路点位置
        location_distance = None
        if self.ego_vehicle_road_point and self.ego_vehicle_road_point.next(1):
            location_distance = abs(
                ((center_wp0.y - center_wp1.y) * (ego_location.x - center_wp1.x) - (
                    center_wp0.x - center_wp1.x) * (
                     ego_location.y - center_wp1.y)) / (math.sqrt(
                    (center_wp0.y - center_wp1.y) ** 2 + (center_wp0.x - center_wp1.x) ** 2) + 1e-8))

        # 最终的偏差距离选择，当location_distance存在，且两者之间的距离小于1时，取location形式的距离
        if location_distance and abs(gps_distance - location_distance) < 1:
            distance = location_distance
            distance_flag = False
        else:
            distance = gps_distance
            distance_flag = True
        # print(location_distance, gps_distance)

        '''计算自车与路线的角度偏差'''
        if type(nearly_tp[0]) == np.ndarray:
            location = np.array([pos[0], pos[1]])  # 车辆的GPS数据, 是在carla坐标系下
            tail_close_pt = self._rotate_point(np.array([0.1, 0.0]), imu[3])  # 绕原点旋转一定的角度后的坐标
            tail_close_pt = location + tail_close_pt  # 车辆前端的carla坐标系

            vector1 = tail_close_pt - location  # 车辆向量
            vector2 = nearly_tp[1] - nearly_tp[0]  # 路线向量

            # 计算Vetor1和Vetor2之间的夹角
            theta = (vector1[0] * vector2[0] + vector1[1] * vector2[1]) / (
                    math.sqrt(vector1[0] ** 2 + vector1[1] ** 2) * math.sqrt(vector2[0] ** 2 + vector2[1] ** 2) + 1e-8)
            theta = max(theta, -1)
            theta = min(theta, 1)
            theta = np.arccos(theta)
            if theta == np.inf or np.isnan(theta):
                theta = random.uniform(0, math.pi / 60)
            degree = abs(180 * theta / np.pi)  # 将弧度转换为角度，这里的角度为恒为正值
            if degree > 180:
                degree = 360 - degree  # 保证角度在0-180度之间
        else:
            degree = 3.
        return distance, degree, distance_flag

    def _rotate_point(self, point, angle):
        """
        rotate a given point by a given angle，一个坐标点绕一个角度旋转后的点坐标
        """
        x_ = math.cos(math.radians(angle)) * point[0] - math.sin(math.radians(angle)) * point[1]
        y_ = math.sin(math.radians(angle)) * point[0] + math.cos(math.radians(angle)) * point[1]
        return np.array([x_, y_])

    def _lidar_to_ego_coordinate(self, lidar):
        """
        Converts the LiDAR points given by the simulator into the ego agents coordinate system
        :param lidar: the LiDAR point cloud as provided in the input of run_step
        :return: lidar where the points are w.r.t. 0/0/0 of the car and the carla coordinate system.
        """
        yaw = np.deg2rad(-90.0)
        rotation_matrix = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])

        translation = np.array([0.0, 0.0, 2.5])

        # The double transpose is a trick to compute all the points together.
        ego_lidar = (rotation_matrix @ lidar[1][:, :3].T).T + translation

        return ego_lidar

    def _lidar_to_histogram_features(self, lidar, use_ground_plane):
        """
        Convert LiDAR point cloud into 2-bin histogram over a fixed size grid
        :param lidar: (N,3) numpy, LiDAR point cloud
        :param use_ground_plane, whether to use the ground plane
        :return: (2, H, W) numpy, LiDAR as sparse image
        """

        def splat_points(point_cloud):
            # 256 x 256 grid
            xbins = np.linspace(-32, 32,
                                (32 - (-32)) * int(4.0) + 1)
            ybins = np.linspace(-32, 32,
                                (32 - (-32)) * int(4.0) + 1)
            hist = np.histogramdd(point_cloud[:, :2], bins=(xbins, ybins))[0]
            hist[hist > 5] = 5
            overhead_splat = hist / 5
            # The transpose here is an efficient axis swap.
            # Comes from the fact that carla is x front, y right, whereas the image is y front, x right
            # (x height channel, y width channel)
            return overhead_splat.T

        # Remove points above the vehicle
        lidar = lidar[lidar[..., 2] < 100.0]
        below = lidar[lidar[..., 2] <= 0.2]
        above = lidar[lidar[..., 2] > 0.2]
        below_features = splat_points(below)
        above_features = splat_points(above)
        if use_ground_plane:
            features = np.stack([below_features, above_features], axis=-1)
        else:
            features = np.stack([above_features], axis=-1)
        features = np.transpose(features, (2, 0, 1)).astype(np.float32)
        return features

    def _preprocess_compass(self, compass):
        """
        Checks the compass for Nans and rotates it into the default CARLA coordinate system with range [-pi,pi].
        :param compass: compass value provided by the IMU, in radian
        :return: yaw of the car in radian in the CARLA coordinate system.
        """
        if math.isnan(compass):  # simulation bug
            compass = 0.0
        # cmpass坐标系和carla标准坐标系相差90度
        compass = normalize_angle(compass - np.deg2rad(90.0))

        return compass

    def _align_lidar(self, lidar, x, y, orientation, x_target, y_target, orientation_target):

        def algin_lidar(lidar, translation, yaw):
            """
            Translates and rotates a LiDAR into a new coordinate system.
            Rotation is inverse to translation and yaw
            :param lidar: numpy LiDAR point cloud (N,3)
            :param translation: translations in meters
            :param yaw: yaw angle in radians
            :return: numpy LiDAR point cloud in the new coordinate system.
            """

            rotation_matrix = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])

            aligned_lidar = (rotation_matrix.T @ (lidar - translation).T).T

            return aligned_lidar

        pos_diff = np.array([x_target, y_target, 0.0]) - np.array([x, y, 0.0])
        rot_diff = normalize_angle(orientation_target - orientation)

        # Rotate difference vector from global to local coordinate system.
        rotation_matrix = np.array([[np.cos(orientation_target), -np.sin(orientation_target), 0.0],
                                    [np.sin(orientation_target),
                                     np.cos(orientation_target), 0.0], [0.0, 0.0, 1.0]])
        pos_diff = rotation_matrix.T @ pos_diff

        return algin_lidar(lidar, pos_diff, rot_diff)


def normalize_angle(x):
    x = x % (2 * np.pi)  # force in range [0, 2 pi)
    if x > np.pi:  # move to [-pi, pi)
        x -= 2 * np.pi
    return x


'''**********************卡尔曼滤波器使用的方法******************************'''
def bicycle_model_forward(x, dt, steer, throttle, brake):
    # Kinematic bicycle model.
    # Numbers are the tuned parameters from World on Rails
    front_wb = -0.090769015
    rear_wb = 1.4178275

    steer_gain = 0.36848336
    brake_accel = -4.952399
    throt_accel = 0.5633837

    locs_0 = x[0]
    locs_1 = x[1]
    yaw = x[2]
    speed = x[3]

    if brake:
        accel = brake_accel
    else:
        accel = throt_accel * throttle

    wheel = steer_gain * steer

    beta = math.atan(rear_wb / (front_wb + rear_wb) * math.tan(wheel))
    next_locs_0 = locs_0.item() + speed * math.cos(yaw + beta) * dt
    next_locs_1 = locs_1.item() + speed * math.sin(yaw + beta) * dt
    next_yaws = yaw + speed / rear_wb * math.sin(beta) * dt
    next_speed = speed + accel * dt
    next_speed = next_speed * (next_speed > 0.0)  # Fast ReLU

    next_state_x = np.array([next_locs_0, next_locs_1, next_yaws, next_speed])

    return next_state_x


def measurement_function_hx(vehicle_state):
    '''
      For now we use the same internal state as the measurement state
      :param vehicle_state: VehicleState vehicle state variable containing
                            an internal state of the vehicle from the filter
      :return: np array: describes the vehicle state as numpy array.
                         0: pos_x, 1: pos_y, 2: rotatoion, 3: speed
      '''
    return vehicle_state


def state_mean(state, wm):
    '''
      We use the arctan of the average of sin and cos of the angle to calculate
      the average of orientations.
      :param state: array of states to be averaged. First index is the timestep.
      :param wm:
      :return:
      '''
    x = np.zeros(4)
    sum_sin = np.sum(np.dot(np.sin(state[:, 2]), wm))
    sum_cos = np.sum(np.dot(np.cos(state[:, 2]), wm))
    x[0] = np.sum(np.dot(state[:, 0], wm))
    x[1] = np.sum(np.dot(state[:, 1], wm))
    x[2] = math.atan2(sum_sin, sum_cos)
    x[3] = np.sum(np.dot(state[:, 3], wm))

    return x


def measurement_mean(state, wm):
    '''
    We use the arctan of the average of sin and cos of the angle to
    calculate the average of orientations.
    :param state: array of states to be averaged. First index is the
    timestep.
    '''
    x = np.zeros(4)
    sum_sin = np.sum(np.dot(np.sin(state[:, 2]), wm))
    sum_cos = np.sum(np.dot(np.cos(state[:, 2]), wm))
    x[0] = np.sum(np.dot(state[:, 0], wm))
    x[1] = np.sum(np.dot(state[:, 1], wm))
    x[2] = math.atan2(sum_sin, sum_cos)
    x[3] = np.sum(np.dot(state[:, 3], wm))

    return x


def residual_state_x(a, b):
    y = a - b
    y[2] = normalize_angle(y[2])
    return y


def residual_measurement_h(a, b):
    y = a - b
    y[2] = normalize_angle(y[2])
    return y

# ================ traffic_light_reward: 0 ~ 1 ============================
# 路灯为不为绿灯，车辆不是右转，让车辆学会停车。
# if self.core.ego_vehicle.get_traffic_light_state() != carla.TrafficLightState.Green and tick_data['speed'] > -1 and (not self.ego_vehicle_road_point.is_junction):
#     traffic_light_location = self.core.ego_vehicle.get_traffic_light().get_transform().location
#     ego_vehicle_location = self.core.ego_vehicle.get_location()
#     distance = np.sqrt((traffic_light_location.x - ego_vehicle_location.x) ** 2 + (traffic_light_location.y - ego_vehicle_location.y) ** 2)
#     throttle_event_reward -= distance * -2.5 + 20  # 增大惩罚，学会及时停车
#     if distance < 5:
#         throttle_event_reward -= 20
#         error_message = "Run a traffic light!"
#         done = 1
#         throttle_done = 1


# # 防止车辆原地转圈
# if step > 5000:
#     error_message = "timeout"
#     steer_done = 1
#     throttle_done = 1
#     steer_event_reward -= 200  # 5
#     throttle_event_reward -= 200  # 5
#     done = 1

# 当检查到前方障碍物车辆时的速度奖励
# detect_obstacle = False
# if tick_data['speed'] < 4:
#     detect_obstacle = tick_data['obstacle'] > -1 and tick_data['obstacle'] < 23
# elif tick_data['speed'] < 6.5:
#     detect_obstacle = tick_data['obstacle'] > -1 and tick_data['obstacle'] < 32
# elif tick_data['speed'] < 9:
#     detect_obstacle = tick_data['obstacle'] > -1 and tick_data['obstacle'] < 42

# 让车辆在停止后学会启动,让车辆赶紧启动起来过去
# if ((tick_data['obstacle'] == -1 and max_speed > tick_data['speed'] > 3.) or (tick_data['obstacle'] > 18 and max_speed > tick_data['speed'] > 2.) or (tick_data['obstacle'] > 10 and max_speed > tick_data['speed'] > 0.4)) and action_coverage:
#     if not self.begin_flag:
#         throttle_event_reward += 1
#         # self.traffic_light_num += 1
#         # if self.traffic_light_num > 50 and self.config.training:
#         #     throttle_event_reward -= 50
#         #     error_message = "Startup failure!"
#         #     done = 1
#         #     throttle_done = 1
# else:
#     self.traffic_light_num = 0
#     self.begin_flag = False


# ================ vehicle_blocked_reward: 0 ~ 1 ============================
# if tick_data['speed'] < 1 and (step - self.last_event_timestamp) > self.config.vehicle_block_time:
#   self.last_event_timestamp = step
#   done = 1
#   throttle_event_reward -= 50  # 2
#   throttle_done = 1
#   error_message = "vehicle blocked"
# if len(tick_data['new_event_list']) > 0 or tick_data['speed'] > 1:
#   self.last_event_timestamp = step