import copy
import logging
import numpy as np
import time
from threading import Thread

from queue import Queue
from queue import Empty

import carla
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime


def threaded(fn):
    def wrapper(*args, **kwargs):
        thread = Thread(target=fn, args=args, kwargs=kwargs)
        thread.setDaemon(True)
        thread.start()

        return thread
    return wrapper


class SensorConfigurationInvalid(Exception):
    """
    Exceptions thrown when the sensors used by the agent are not allowed for that specific submissions
    """

    def __init__(self, message):
        super(SensorConfigurationInvalid, self).__init__(message)


class SensorReceivedNoData(Exception):
    """
    Exceptions thrown when the sensors used by the agent take too long to receive data
    """

    def __init__(self, message):
        super(SensorReceivedNoData, self).__init__(message)


class GenericMeasurement(object):
    """
    速度传感器数据的类
    """
    def __init__(self, data, frame):
        self.data = data
        self.frame = frame


class BaseReader(object):
    def __init__(self, vehicle, reading_frequency=1.0):
        self._vehicle = vehicle
        self._reading_frequency = reading_frequency
        self._callback = None
        self._run_ps = True
        self.run()

    def __call__(self):
        pass

    @threaded
    def run(self):
        first_time = True
        latest_time = GameTime.get_time()
        while self._run_ps:
            if self._callback is not None:
                current_time = GameTime.get_time()
                # 速度传感器在仿真的新的每帧都进行参数更新
                # Second part forces the sensors to send data at the first tick, regardless of frequency
                if current_time - latest_time > (1 / self._reading_frequency) \
                        or (first_time and GameTime.get_frame() != 0):
                    self._callback(GenericMeasurement(self.__call__(), GameTime.get_frame()))
                    latest_time = GameTime.get_time()
                    first_time = False

                else:
                    # print('current_time: ', current_time, latest_time, 1 / self._reading_frequency)
                    time.sleep(0.001)

    def listen(self, callback):
        # 在sensor_interface中进行注册
        self._callback = callback

    def stop(self):
        self._run_ps = False
        self._callback = None

    def destroy(self):
        self._run_ps = False
        self._callback = None


class SpeedometerReader(BaseReader):
    """
    Sensor to measure the speed of the vehicle.
    """
    MAX_CONNECTION_ATTEMPTS = 10

    def _get_forward_speed(self, transform=None, velocity=None):
        """ Convert the vehicle transform directly to forward speed """
        if not velocity:
            velocity = self._vehicle.get_velocity()
        if not transform:
            transform = self._vehicle.get_transform()

        vel_np = np.array([velocity.x, velocity.y, velocity.z])
        pitch = np.deg2rad(transform.rotation.pitch)
        yaw = np.deg2rad(transform.rotation.yaw)
        orientation = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        speed = np.dot(vel_np, orientation)
        return speed

    def __call__(self):
        """ We convert the vehicle physics information into a convenient dictionary """

        # protect this access against timeout
        attempts = 0
        while attempts < self.MAX_CONNECTION_ATTEMPTS:
            try:
                velocity = self._vehicle.get_velocity()
                transform = self._vehicle.get_transform()
                break
            except Exception:
                attempts += 1
                time.sleep(0.2)
                continue

        return {'speed': self._get_forward_speed(transform=transform, velocity=velocity)}


class OpenDriveMapReader(BaseReader):
    def __call__(self):
        return {'opendrive': CarlaDataProvider.get_map().to_opendrive()}


class CallBack(object):
    def __init__(self, tag, sensor_type, sensor, data_provider):
        self._tag = tag
        self._data_provider = data_provider

        self._data_provider.register_sensor(tag, sensor_type, sensor)

    def __call__(self, data):
        if isinstance(data, carla.libcarla.Image):
            self._parse_image_cb(data, self._tag)
        elif isinstance(data, carla.libcarla.LidarMeasurement):
            self._parse_lidar_cb(data, self._tag)
        elif isinstance(data, carla.libcarla.RadarMeasurement):
            self._parse_radar_cb(data, self._tag)
        elif isinstance(data, carla.libcarla.GnssMeasurement):
            self._parse_gnss_cb(data, self._tag)
        elif isinstance(data, carla.libcarla.IMUMeasurement):
            self._parse_imu_cb(data, self._tag)
        elif isinstance(data, carla.libcarla.ObstacleDetectionEvent):
            self._parse_obstacle_cb(data, self._tag)
        elif isinstance(data, GenericMeasurement):  # 这个是速度传感器用的
            self._parse_pseudosensor(data, self._tag)
        else:
            logging.error('No callback method for this sensor.')

    # Parsing CARLA physical Sensors
    def _parse_image_cb(self, image, tag):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = copy.deepcopy(array)
        array = np.reshape(array, (image.height, image.width, 4))
        self._data_provider.update_sensor(tag, array, image.frame)

    def _parse_lidar_cb(self, lidar_data, tag):
        points = np.frombuffer(lidar_data.raw_data, dtype=np.dtype('f4'))
        points = copy.deepcopy(points)
        points = np.reshape(points, (int(points.shape[0] / 4), 4))
        # points = np.reshape(points, (int(points.shape[0] / 3), 3))
        self._data_provider.update_sensor(tag, points, lidar_data.frame)

    def _parse_radar_cb(self, radar_data, tag):
        # [depth, azimuth, altitute, velocity]
        points = np.frombuffer(radar_data.raw_data, dtype=np.dtype('f4'))
        points = copy.deepcopy(points)
        points = np.reshape(points, (int(points.shape[0] / 4), 4))
        points = np.flip(points, 1)
        self._data_provider.update_sensor(tag, points, radar_data.frame)

    def _parse_gnss_cb(self, gnss_data, tag):
        array = np.array([gnss_data.latitude,
                          gnss_data.longitude,
                          gnss_data.altitude], dtype=np.float64)
        self._data_provider.update_sensor(tag, array, gnss_data.frame)

    def _parse_obstacle_cb(self, obstacle_data, tag):
        # 忽略type_id中包含static或者traffic并且不包含sidewalk的障碍物，这句话像是多余的，因为障碍物传感器只探测动态物体
        if ('static' in obstacle_data.other_actor.type_id or 'traffic' in obstacle_data.other_actor.type_id) \
                and 'sidewalk' not in obstacle_data.other_actor.type_id:
            return
        array = [obstacle_data.distance, obstacle_data.other_actor]
        self._data_provider.update_sensor(tag, array, obstacle_data.frame)

    def _parse_imu_cb(self, imu_data, tag):
        array = np.array([imu_data.transform.location.x,
                          imu_data.transform.location.y,
                          imu_data.transform.location.z,
                          imu_data.transform.rotation.yaw,
                          imu_data.accelerometer.x,
                          imu_data.accelerometer.y,
                          imu_data.accelerometer.z,
                          imu_data.gyroscope.x,
                          imu_data.gyroscope.y,
                          imu_data.gyroscope.z,
                          imu_data.compass
                         ], dtype=np.float64)
        self._data_provider.update_sensor(tag, array, imu_data.frame)

    # 解析速度传感器
    def _parse_pseudosensor(self, package, tag):
        self._data_provider.update_sensor(tag, package.data, package.frame)


class SensorInterface(object):
    def __init__(self):
        self._sensors_objects = {}
        self._data_buffers = {}
        self._new_data_buffers = Queue()  # 因为队列是没有清空方法的
        self._queue_timeout = 60
        self._obstacle_object = {}
        self._timestamps = {}

        # Only sensor that doesn't get the data on tick, needs special treatment
        self._opendrive_tag = None

    def register_sensor(self, tag, sensor_type, sensor):
        if tag in self._sensors_objects:
            raise SensorConfigurationInvalid("Duplicated sensor tag [{}]".format(tag))
        if sensor_type == "sensor.other.obstacle":
            self._obstacle_object[tag] = sensor
            self._timestamps[tag] = -1
            self._data_buffers[tag] = None
        else:
            self._sensors_objects[tag] = sensor

        if sensor_type == 'sensor.opendrive_map':
            self._opendrive_tag = tag

    def update_sensor(self, tag, data, timestamp):
        """
        向队列中写入的元组包含(tag, data, timestamp)
        """
        # print("Updating {} - {}".format(tag, timestamp))
        # 只有障碍物传感器的data和timestamp放在两个字典中
        if tag in self._obstacle_object:
            self._data_buffers[tag] = data
            self._timestamps[tag] = timestamp
        else:
            if tag not in self._sensors_objects:
                # 这里raise可能会终止一个进程
                # 因为传感器被销毁了，所以，我没有必要将
                # raise SensorConfigurationInvalid("The sensor with tag [{}] has not been created!".format(tag))
                return

            self._new_data_buffers.put((tag, timestamp, data))

    def get_data(self):
        try:
            data_dict = {}
            while len(data_dict.keys()) < len(self._sensors_objects.keys()):
                # Don't wait for the opendrive sensor
                if self._opendrive_tag and self._opendrive_tag not in data_dict.keys() \
                        and len(self._sensors_objects.keys()) == len(data_dict.keys()) + 1:
                    break
                sensor_data = self._new_data_buffers.get(True, self._queue_timeout)
                # print("Getting {} - {}".format(sensor_data[0], sensor_data[1]))
                data_dict[sensor_data[0]] = (sensor_data[1], sensor_data[2])
            for key in self._obstacle_object.keys():
                data_dict[key] = (self._timestamps[key], self._data_buffers[key])
        except Empty:
            print("A sensor took too long to send their data")
            return None

        return data_dict

    def clear_obstacle(self, tag):
        """
        清除障碍物传感器的数据
        因为其他传感器使用的是队列，取出时就被清除，而障碍物传感器的数据需要手动清除
        """
        if tag in self._obstacle_object.keys():
            self._timestamps[tag] = -1
            self._data_buffers[tag] = None

    def destroy(self):
        # 清空queue
        while not self._new_data_buffers.empty():
            self._new_data_buffers.get()
        self._sensors_objects = {}
        self._obstacle_object = {}
        self._data_buffers = {}
        self._timestamps = {}
        self._opendrive_tag = None