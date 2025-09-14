# V1

import numpy as np
from collections import deque


class RoutePlanner(object):
    """全局路径规划"""
    def __init__(self, min_distance, max_distance):
        self.route = deque()  # 存放全局路径点的双向队列
        self.min_distance = min_distance  # 最大距离
        self.max_distance = max_distance  # 最小距离

        # self.mean = np.array([49.0, 8.0])
        # self.scale = np.array([111324.60662786, 73032.1570362])
        self.mean = np.array([49.0, 49.0])
        self.scale = np.array([111324.60662786, 111324.60662786])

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
                pos -= self.mean
                pos *= self.scale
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
        获取下一个路径点的坐标和命令，以及剩下的路径点列表
        """
        to_pop = 0  # 最小距离处的索引
        farthest_in_range = -np.inf
        cumulative_distance = 0.0  # 累积距离
        route_list = [self.route[0][0]]  # 剩余的路径点列表

        # 如果全局路径规划仅有一个路径点，这个是防止一开始的全局路径中仅有一个路径点
        if len(self.route) == 1:
            return self.route[0][0], self.route[0][1], route_list

        for i in range(1, len(self.route)):
            if cumulative_distance > self.max_distance:  # 大于最大距离则不遍历
                break
            cumulative_distance += self.get_dis(self.route[i][0], self.route[i - 1][0])  # 累积距离
            route_list.append(self.route[i][0])  # 将最大距离内的路径点坐标放在route_list中

            distance = self.get_dis(self.route[i][0], gps)  # 计算与当前位置的距离
            if distance <= self.min_distance and distance > farthest_in_range:  # 找到最小距离内距离最小距离处最近的索引
                farthest_in_range = distance
                to_pop = i

        # 遍历最小距离内的路径点，将最小距离内的路径点删除（至少保留两个路径点）
        for _ in range(to_pop):
            if len(self.route) > 2:  # 至少保留2个路径点
                self.route.popleft()  # 将最近的路径点删除
                del route_list[0]  # 将最近的路径点删除

        # 返回最小距离外的第一个路径点的坐标、命令和路径点列表
        return self.route[1][0], self.route[1][1], route_list

# V2
import numpy as np
from collections import deque


class RoutePlanner(object):
  """全局路径规划"""

  def __init__(self, min_distance, max_distance):
    self.route = deque()  # 存放全局路径点的双向队列
    self.route_list = []
    self.min_distance = min_distance  # 最大距离
    self.max_distance = max_distance  # 最小距离

    # self.mean = np.array([49.0, 8.0])
    # self.scale = np.array([111324.60662786, 73032.1570362])
    self.mean = np.array([49.0, 49.0])
    self.scale = np.array([111324.60662786, 111324.60662786])

  def set_route(self, global_plan, gps=False):
    """
        将全局路径规划的路径点放在route中
        """
    self.route.clear()
    self.route_list = []

    # 遍历每一个路径点
    for pos, cmd in global_plan:
      # 如果为gps格式
      if gps:
        pos = np.array([pos['lat'], pos['lon']])
        pos -= self.mean
        pos *= self.scale
      # 如果为世界坐标格式
      else:
        pos = np.array([pos.location.x, pos.location.y])
        pos -= self.mean

      self.route.append((pos, cmd))
      self.route_list.append(pos)

  def get_dis(self, node_1, node_2):
    """
        计算两个点的距离
        """
    return np.sqrt((node_1[0] - node_2[0]) ** 2 + (node_1[1] - node_2[1]) ** 2)

  def run_step(self, gps):
    """
        获取下一个路径点的坐标和命令，以及剩下的路径点列表，这个方法每个step都要执行
    """
    to_pop = 0  # 最小距离处的索引
    farthest_in_range = -np.inf
    cumulative_distance = 0.0  # 累积距离

    min_distance = 25.
    nearly_tp = [None, None]

    '''找到距离自我车辆最近的路点'''
    for i in range(len(self.route_list) - 1):
      distance = self.get_dis(self.route_list[i], gps)  # 计算每个路径点与当前位置的距离
      if distance <= min_distance:
        nearly_tp[0] = self.route_list[i]
        nearly_tp[1] = self.route_list[i + 1]
        min_distance = distance
    # 防止nearly_tp的元素为None，导致程序出错
    if nearly_tp[0] is None or nearly_tp[0] is None:
      nearly_tp[0] = self.route[0]
      nearly_tp[1] = self.route[1]

    # 如果全局路径规划仅有一个路径点，这个是防止一开始的全局路径中仅有一个路径点
    if len(self.route) == 1:
      return self.route[0][0], self.route[0][1], nearly_tp

    '''更新route'''
    for i in range(1, len(self.route)):
      if cumulative_distance > self.max_distance:  # 大于最大距离则不遍历
        break
      cumulative_distance += self.get_dis(self.route[i][0], self.route[i - 1][0])  # 累积距离

      distance = self.get_dis(self.route[i][0], gps)  # 计算与当前位置的距离
      if distance <= self.min_distance and distance > farthest_in_range:  # 找到最小距离内距离最小距离处最近的索引
        farthest_in_range = distance
        to_pop = i

    # 遍历最小距离内的路径点，将最小距离内的路径点删除（至少保留两个路径点）
    for _ in range(to_pop):
      if len(self.route) > 2:  # 至少保留2个路径点
        self.route.popleft()  # 将最近的路径点删除

    # 返回最小距离外的第一个路径点的坐标、命令和路径点列表
    return self.route[1][0], self.route[1][1], nearly_tp
