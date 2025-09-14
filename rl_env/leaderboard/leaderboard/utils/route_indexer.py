"""测试用的路线索引器"""
import copy
import os

import carla
from leaderboard.utils.route_parser import RouteParser

# nocrash允许的天气
WEATHERS = {
    1: carla.WeatherParameters.ClearNoon,
    3: carla.WeatherParameters.WetNoon,
    6: carla.WeatherParameters.HardRainNoon,
    8: carla.WeatherParameters.ClearSunset,
    10: carla.WeatherParameters.WetSunset,
    14: carla.WeatherParameters.SoftRainSunset,
}


class RouteIndexer():
    def __init__(self, current_index, routes_file, scenarios_file, scene_difficulty, weather_option=0):
        self._current_index = current_index
        self._routes_file = routes_file
        self._scenarios_file = scenarios_file
        self._configs_list = []
        self._route_index = 0
        # 如果存在这个文件，就从这个文件中读取上次超时的索引数
        if os.path.exists(current_index):
            with open(current_index, 'r') as file:
                data = file.read()
                self._route_index = int(data)
        print('重启后的测试路线索引', self._route_index)

        # retrieve routes
        route_descriptions_list = RouteParser.parse_routes_file(self._routes_file, self._scenarios_file, False, weather_option)
        if weather_option == 0:
            self.n_routes = len(route_descriptions_list)
            for i, config in enumerate(route_descriptions_list):
                config.index = i
                config.scene_difficulty = scene_difficulty
                self._configs_list.append(copy.copy(config))
        elif weather_option == 1:
            self.n_routes = 4 * len(route_descriptions_list)
            cnt = 0
            for i, config in enumerate(route_descriptions_list):
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[1]
                self._configs_list.append(copy.copy(config))
                cnt += 1
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[3]
                self._configs_list.append(copy.copy(config))
                cnt += 1
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[6]
                self._configs_list.append(copy.copy(config))
                cnt += 1
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[8]
                self._configs_list.append(copy.copy(config))
                cnt += 1
        else:
            self.n_routes = 2 * len(route_descriptions_list)
            cnt = 0
            for i, config in enumerate(route_descriptions_list):
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[10]
                self._configs_list.append(copy.copy(config))
                cnt += 1
                config.index = cnt
                config.scene_difficulty = scene_difficulty
                config.weather = WEATHERS[14]
                self._configs_list.append(copy.copy(config))
                cnt += 1

    def peek(self):
        return True

    def next(self):
        route_index = self._route_index
        # 记录当前测试路线的索引
        with open(self._current_index, 'w') as file:
            file.write(str(self._route_index))
        self._route_index += 1
        self._route_index %= self.n_routes
        return self._configs_list[route_index]

