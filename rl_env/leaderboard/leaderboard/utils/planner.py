import numpy as np
from collections import deque


class RoutePlanner(object):
  """全局路径规划， 这个类只用于carla_core.py文件中来初始化"""

  def __init__(self, min_distance, max_distance):
    self.route = deque()  # 存放全局路径点的双向队列
    self.min_distance = min_distance  # 最大距离
    self.max_distance = max_distance  # 最小距离

    # 这里使用garge中的数据，这个数据影响将GPS数据转换为carla坐标系数据
    # 只要是GPS转carla坐标系
    self.mean = np.array([0.0, 0.0])
    self.scale = np.array([111324.60662786, 111319.490945])

  def convert_gps_to_carla(self, gps):
    """
    Converts GPS signal into the CARLA coordinate frame
    :param gps: gps from gnss sensor
    :return: gps as numpy array in CARLA coordinates
    """
    gps = (gps - self.mean) * self.scale
    # GPS uses a different coordinate system than CARLA.
    # This converts from GPS -> CARLA (90° rotation)
    gps = np.array([gps[1], -gps[0]])
    return gps

  def set_route(self, global_plan, gps=False):
    """
        将全局路径规划的路径点放在route中
        """
    self.route.clear()

    # 遍历每一个路径点
    for pos, cmd in global_plan:
      # 如果为gps格式
      if gps:
        pos = np.array([pos['lat'], pos['lon']])
        pos = self.convert_gps_to_carla(pos)  # 将gps转换为carla坐标系
      # 如果为世界坐标格式
      else:
        pos = np.array([pos.location.x, pos.location.y])
        pos -= self.mean

      self.route.append((pos, cmd))

  def get_dis(self, node_1, node_2):
    """
        计算两个点的距离
        """
    return np.sqrt((node_1[0] - node_2[0]) ** 2 + (node_1[1] - node_2[1]) ** 2)

  def run_step(self, gps):
    """
        获取下一个路径点的坐标和命令，以及剩下的路径点列表，这个方法每个step都要执行
    """
    to_pop = 0  # 最近路径点的索引
    farthest_in_range = -np.inf

    min_distance = 25.
    nearly_tp = [None, None]

    # 如果全局路径规划仅有一个路径点，这个是防止一开始的全局路径中仅有一个路径点,这个应该不会发生
    if len(self.route) == 1:
      return self.route[0][0], self.route[0][1], nearly_tp

    '''更新route'''
    pos = self.route[1][0]
    command = self.route[1][1]
    # 遍历每一个路径点
    for i in range(len(self.route) - 1):
      distance = self.get_dis(self.route[i][0], gps)  # 计算与当前位置的距离

      # 不遍历大于最小距离的路点
      if distance > self.min_distance:
        break

      # 找到目标路径点
      if distance <= self.min_distance and distance > farthest_in_range:  # 找到最小距离内距离最小距离处最近的索引
        farthest_in_range = distance
        pos = self.route[i][0]
        command = self.route[i][1]

      # 找到距离车辆最近的路径点
      if distance <= min_distance:
        nearly_tp[0] = self.route[i][0]
        nearly_tp[1] = self.route[i + 1][0]
        min_distance = distance
        to_pop = i  # 最近路径点的索引

    # 删除最近路径点后面的路径点
    for _ in range(to_pop):
      if len(self.route) > 2:  # 至少保留2个路径点
        self.route.popleft()  # 将最近的路径点删除

    # 防止nearly_tp的元素为None，导致程序出错
    if nearly_tp[0] is None or nearly_tp[1] is None:
      nearly_tp[0] = self.route[0][0]
      nearly_tp[1] = self.route[1][0]

    # 返回最小距离外的第一个路径点的坐标、命令和路径点列表
    return pos, command, nearly_tp
