#!/usr/bin/env python

from __future__ import print_function

import time

import carla
import csv

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

from leaderboard.scenarios.route_scenario import RouteScenario
from leaderboard.utils.priority_route_indexer import PriorityRouteIndexer
from leaderboard.utils.route_indexer import RouteIndexer
from leaderboard.envs.sensor_interface import SensorInterface, CallBack, OpenDriveMapReader, SpeedometerReader, \
    SensorConfigurationInvalid

from leaderboard.utils.planner import RoutePlanner

from utils.logger import logger


class CarlaCore:
    """
    处理有关 CARLA 功能的类
    """

    def __init__(self, config):
        self.config = config
        self.debug_mode = config.debug  # 是否debug，在路线场景类中使用
        self._timeout = config.timeout  # tick的超时
        self.agent_sensor_list = config.sensor_list  # 定义的传感器列表
        self.average_completion_ratio_path = config.average_completion_ratio_path  # 路线完成率路径

        self.ego_vehicle = None
        self._sensors_list = []  # 已创建的传感器列表
        self.scenario_class = None
        self.scenario = None
        self.scenario_tree = None

        self._timestamp_last_run = 0.0
        self.route_name = -1
        self._vehicle_lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam

        # 初始化传感器interface
        self.sensor_interface = SensorInterface()

        # 初始化carla客户端
        print('starting client at port {}.'.format(config.port))
        self.client = carla.Client(config.host, config.port)
        self.client.set_timeout(config.client_timeout)

        # 初始化交通管理器,交通管理器用于管理背景车辆-交通管理器的端口为客户端的端口加3
        # 设置交通管理器为同步模式，并设置随机种子
        trafficManagerPort = config.port + 3
        self.traffic_manager = self.client.get_trafficmanager(trafficManagerPort)
        self.trafficManagerPort = trafficManagerPort
        self.trafficManagerSeed = config.rank
        self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_random_device_seed(self.trafficManagerSeed)
        self.traffic_manager.set_global_distance_to_leading_vehicle(3)  # 设置全局车辆之间的停车距离

        # 初始化carla世界，因为一直在一个town中训练，所以只需要加载一次world
        self.world = self.client.load_world(config.town)

        # 设置世界为同步模式
        settings = self.world.get_settings()
        settings.fixed_delta_seconds = 1.0 / config.frame_rate
        settings.synchronous_mode = True
        self.world.apply_settings(settings)

        # 在carladataprovider中进行注册
        CarlaDataProvider.set_client(self.client)
        CarlaDataProvider.set_world(self.world)
        CarlaDataProvider.set_traffic_manager_port(self.trafficManagerPort)
        if CarlaDataProvider.is_sync_mode():
            self.world.tick(self._timeout)
        else:
            self.world.wait_for_tick(self._timeout)

        # 初始化路线索引器，训练时是乱序的，测试时是顺序的
        self.route_indexer = None
        if config.training is False:
            self.route_indexer = RouteIndexer(config.current_index, config.routes, config.scenarios, config.scene_difficulty, weather_option=config.weather_option)
        else:
            self.route_indexer = PriorityRouteIndexer(config.routes, config.scenarios, config.scene_difficulty, weather_option=config.weather_option)

        # 初始化路线规划器
        self._waypoint_planner = RoutePlanner(4.0, 50)

        # 设置行人横穿马路的比例，这里设置行人不横穿马路
        self.world.set_pedestrians_cross_factor(0.0)

        # 将所有信号灯都设置为绿色
        # light_actor_list = self.world.get_actors().filter('*traffic_light*')
        # for light_actor in light_actor_list:
        #     light_actor.set_state(carla.TrafficLightState.Green)
        #     light_actor.freeze(True)

        print(config.rank, '随机种子', CarlaDataProvider.seed)

    def reset_scenario(self):
        """
        重置场景(包括传感器、自我车辆、路线场景[other_actors，包括背景车辆]）
        先销毁再生成
        """

        '''1. 销毁传感器、自我车辆和场景'''
        # 销毁传感器，传感器不在carla dataprovider中注册，需要单独销毁
        for i, _ in enumerate(self._sensors_list):
            if self._sensors_list[i] is not None:
                self._sensors_list[i].stop()
                self._sensors_list[i].destroy()
                self._sensors_list[i] = None
        self._sensors_list = []

        # 销毁sensor_interface，不直接移除sensor_interface对象，仅清空他里面的属性
        if self.sensor_interface is not None:
            self.sensor_interface.destroy()

        # 销毁自我车辆
        if self.ego_vehicle is not None:
            ego_vehicle_id = self.ego_vehicle.id
            CarlaDataProvider.remove_actor_by_id(ego_vehicle_id)
            self.ego_vehicle = None

        # todo:将销毁场景移到这里，然后记录路线完成率放在experiment中-已完成
        # 销毁场景（包括背景车辆）
        self.cleanup_scenario()

        # 重新设置生成场景的随机种子，保证每次生成的场景不同
        CarlaDataProvider.set_traffic_seed()

        '''2. 初始化自我车辆、传感器及其路线场景'''
        i = 10
        while True:
            i = i - 1
            if i == 0:
                print('create route scenario kill')
                i = 10
            # 获取下一个路线索引的配置参数
            config = self.route_indexer.next()
            self.route_name = int(config.name.strip().split('_')[-1])

            # 重置所有交通信号灯，按照红绿黄正常的方法
            self.world.reset_all_traffic_lights()
            # 设置行人横穿马路的比例，这里设置行人不横穿马路
            self.world.set_pedestrians_cross_factor(0.0)

            # 初始化路线场景实例，并创建自我车辆
            scenario = RouteScenario(world=self.world, config=config,
                                     debug_mode=self.debug_mode, center_point_deviation=self.config.center_point_deviation, train_flag=self.config.training)

            if scenario.ego_vehicles is not None:
                # 设置车辆的路线规划
                self._waypoint_planner.set_route(scenario.gps_route, True)

                # 夜晚设置车灯
                if config.weather.sun_altitude_angle < 0.0:
                    for vehicle in scenario.ego_vehicles:
                        vehicle.set_light_state(carla.VehicleLightState(self._vehicle_lights))

                # 设置参数
                self.ego_vehicle = scenario.ego_vehicles[0]  # 自我车辆，不使用列表形式
                self.scenario_class = scenario
                self.scenario = scenario.scenario
                self.scenario_tree = self.scenario.scenario_tree
                break

        self.world.tick(self._timeout)

        '''4. 初始化传感器'''
        self.setup_sensors(self.agent_sensor_list)

    def tick(self, output_action):
        """
        执行车辆控制命令，更新世界，返回新的一帧原始传感器数据
        """

        # 这里的None主要用于env的reset
        if output_action is not None:
            '''1. 执行车辆控制命令'''
            control = carla.VehicleControl()
            control.steer = output_action[0]
            control.throttle = output_action[1]
            control.brake = output_action[2]
            control.manual_gear_shift = False
            self.ego_vehicle.apply_control(control)

            '''2. 更新一次自定义场景的scenario_tree'''
            self.scenario_tree.tick_once()

            '''3. 更新spectator'''
            spectator = CarlaDataProvider.get_world().get_spectator()
            ego_trans = self.ego_vehicle.get_transform()
            spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=50),  # z=50
                                                    carla.Rotation(pitch=-90)))

        '''4. 转到执行动作后的新的一帧，接收新的一帧传感器数据，这个不可以删除'''
        self.world.tick(self._timeout)  # 这句话执行的时间较长，差不多0.12秒左右一次。

        '''5. 更新数据'''
        # 更新GameTime和CarlaDataProvider，直到成功
        while not self._tick_scenario():
            continue

        # 更新原始传感器数据
        sensor_data = self.sensor_interface.get_data()
        self.sensor_interface.clear_obstacle('obstacle')  # 需要手动删除障碍物传感器的数据

        # 遍历所有生成的行人是否到达起始点或者目标点，如果是的话就转向
        for key, (value1, value2) in CarlaDataProvider.walker_point.items():
            walker = self.world.get_actor(int(key))
            # spectator = CarlaDataProvider.get_world().get_spectator()
            # ego_trans = walker.get_transform()
            # spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=20),  # z=50
            #                                         carla.Rotation(pitch=-90)))
            control = walker.get_control()
            # 如果距离起始点的距离小于1.0,并且是对着起始点来的；或者距离目标点的距离小于1.0，并且是对着目标点来的；这两种之一都进行转向
            # 上下走
            if value1.x != value2.x:
                if value1.x < value2.x:
                    if (walker.get_location().distance(value1) <= 1.0 and control.direction.x < 0) or (
                            walker.get_location().distance(value2) <= 1.0 and control.direction.x > 0):
                        x = -control.direction.x
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(x=x, y=0, z=0), speed=1., jump=False))
                else:
                    if (walker.get_location().distance(value1) <= 1.0 and control.direction.x > 0) or (
                            walker.get_location().distance(value2) <= 1.0 and control.direction.x < 0):
                        x = -control.direction.x
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(x=x, y=0, z=0), speed=1., jump=False))
            # 左右走
            else:
                if value1.y < value2.y:
                    if (walker.get_location().distance(value1) <= 1.0 and control.direction.y < 0) or (
                            walker.get_location().distance(value2) <= 1.0 and control.direction.y > 0):
                        y = -control.direction.y
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(x=0, y=y, z=0), speed=1., jump=False))
                else:
                    if (walker.get_location().distance(value1) <= 1.0 and control.direction.y > 0) or (
                            walker.get_location().distance(value2) <= 1.0 and control.direction.y < 0):
                        y = -control.direction.y
                        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(x=0, y=y, z=0), speed=1., jump=False))
        return sensor_data

    def setup_sensors(self, sensors):
        """
        创建用户定义的传感器，并将其连接到ego-vehicle上
        :param sensors: 要创建的传感器列表
        :return:
        """
        bp_library = CarlaDataProvider.get_world().get_blueprint_library()
        for sensor_spec in sensors:
            # 伪传感器
            if sensor_spec['type'].startswith('sensor.opendrive_map'):
                # The HDMap pseudo sensor is created directly here
                sensor = OpenDriveMapReader(self.ego_vehicle, sensor_spec['reading_frequency'])
            elif sensor_spec['type'].startswith('sensor.speedometer'):
                frame_rate = sensor_spec['reading_frequency']
                sensor = SpeedometerReader(self.ego_vehicle, frame_rate)
            # 真实传感器
            else:
                bp = bp_library.find(str(sensor_spec['type']))
                if sensor_spec['type'].startswith('sensor.camera.rgb'):
                    bp.set_attribute('image_size_x', str(sensor_spec['width']))
                    bp.set_attribute('image_size_y', str(sensor_spec['height']))
                    bp.set_attribute('fov', str(sensor_spec['fov']))
                    bp.set_attribute('lens_circle_multiplier', str(3.0))
                    bp.set_attribute('lens_circle_falloff', str(3.0))
                    bp.set_attribute('chromatic_aberration_intensity', str(0.5))
                    bp.set_attribute('chromatic_aberration_offset', str(0))

                    sensor_location = carla.Location(x=sensor_spec['x'], y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                elif sensor_spec['type'].startswith('sensor.camera.semantic_segmentation'):
                    bp.set_attribute('image_size_x', str(sensor_spec['width']))
                    bp.set_attribute('image_size_y', str(sensor_spec['height']))
                    bp.set_attribute('fov', str(sensor_spec['fov']))

                    sensor_location = carla.Location(x=sensor_spec['x'], y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                elif sensor_spec['type'].startswith('sensor.lidar'):
                    bp.set_attribute('range', str(85))
                    bp.set_attribute('rotation_frequency', str(sensor_spec['rotation_frequency']))
                    bp.set_attribute('channels', str(64))
                    bp.set_attribute('upper_fov', str(10))
                    bp.set_attribute('lower_fov', str(-30))
                    bp.set_attribute('points_per_second', str(600000))
                    bp.set_attribute('atmosphere_attenuation_rate', str(0.004))
                    bp.set_attribute('dropoff_general_rate', str(0.45))
                    bp.set_attribute('dropoff_intensity_limit', str(0.8))
                    bp.set_attribute('dropoff_zero_intensity', str(0.4))

                    sensor_location = carla.Location(x=sensor_spec['x'], y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                elif sensor_spec['type'].startswith('sensor.other.radar'):
                    bp.set_attribute('horizontal_fov', str(sensor_spec['fov']))  # degrees
                    bp.set_attribute('vertical_fov', str(sensor_spec['fov']))  # degrees
                    bp.set_attribute('points_per_second', '1500')
                    bp.set_attribute('range', '100')  # meters

                    sensor_location = carla.Location(x=sensor_spec['x'],
                                                     y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                elif sensor_spec['type'].startswith('sensor.other.gnss'):
                    bp.set_attribute('noise_alt_stddev', str(0.000005))
                    bp.set_attribute('noise_lat_stddev', str(0.000005))
                    bp.set_attribute('noise_lon_stddev', str(0.000005))
                    bp.set_attribute('noise_alt_bias', str(0.0))
                    bp.set_attribute('noise_lat_bias', str(0.0))
                    bp.set_attribute('noise_lon_bias', str(0.0))

                    sensor_location = carla.Location(x=sensor_spec['x'],
                                                     y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation()

                elif sensor_spec['type'].startswith('sensor.other.imu'):
                    bp.set_attribute('noise_accel_stddev_x', str(0.001))
                    bp.set_attribute('noise_accel_stddev_y', str(0.001))
                    bp.set_attribute('noise_accel_stddev_z', str(0.015))
                    bp.set_attribute('noise_gyro_stddev_x', str(0.001))
                    bp.set_attribute('noise_gyro_stddev_y', str(0.001))
                    bp.set_attribute('noise_gyro_stddev_z', str(0.001))

                    sensor_location = carla.Location(x=sensor_spec['x'],
                                                     y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                elif sensor_spec['type'].startswith('sensor.other.obstacle'):
                    bp.set_attribute('distance', str(23))
                    bp.set_attribute('hit_radius', str(2.))
                    bp.set_attribute('only_dynamics', "True")
                    bp.set_attribute('debug_linetrace', "False")
                    bp.set_attribute('sensor_tick', str(0.01))

                    sensor_location = carla.Location(x=sensor_spec['x'],
                                                     y=sensor_spec['y'],
                                                     z=sensor_spec['z'])
                    sensor_rotation = carla.Rotation(pitch=sensor_spec['pitch'],
                                                     roll=sensor_spec['roll'],
                                                     yaw=sensor_spec['yaw'])
                # create sensor
                sensor_transform = carla.Transform(sensor_location, sensor_rotation)
                sensor = CarlaDataProvider.get_world().spawn_actor(bp, sensor_transform, self.ego_vehicle)
            # setup callback
            sensor.listen(CallBack(sensor_spec['id'], sensor_spec['type'], sensor, self.sensor_interface))
            self._sensors_list.append(sensor)

        # Tick once to spawn the sensors
        CarlaDataProvider.get_world().tick(self._timeout)

    def _tick_scenario(self):
        """
        在step和restart方法中使用，用于更新GameTime和CarlaDataProvider
        """
        world = CarlaDataProvider.get_world()
        if world:
            snapshot = world.get_snapshot()
            if snapshot:
                timestamp = snapshot.timestamp
            else:
                return False
        else:
            return False

        if self._timestamp_last_run < timestamp.elapsed_seconds:
            self._timestamp_last_run = timestamp.elapsed_seconds
            GameTime.on_carla_tick(timestamp)
            CarlaDataProvider.on_carla_tick()
            return True

        return False

    # 以下是实验部分要调用的函数
    def record_route_completion_rate(self, error_message):
        """
        记录路线完成率，将路线完成率记录在csv文件中
        """
        if self.scenario is not None:
            for criterion in self.scenario.get_criteria():
                if criterion.name == "RouteCompletionTest":
                    completion_ratio = criterion.actual_value
                    with open(self.average_completion_ratio_path, 'a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([self.route_name, completion_ratio])
                    logger.log('route : {}, completion_ratio:{:.2f}, terminate due to {}.'.format(self.route_name,
                                                                                                        completion_ratio,
                                                                                                        error_message))

    def cleanup_scenario(self):
        """
        销毁场景，场景包含背景场景的actors和自定义场景所使用的actors，这些actors统一放入other_actors中
        """
        if self.scenario is not None:
            self.scenario.terminate()  # 终止自定义场景的运行
            self.scenario_class.remove_all_actors()  # 移除所有other_actors

            self.scenario = None
            self.scenario_tree = None
            self.scenario_class = None
