"""训练用的路线索引器"""
import random
import numpy as np
import copy
from leaderboard.utils.route_parser import RouteParser


class PriorityRouteIndexer:
    def __init__(self, routes_file, scenarios_file, scene_difficulty, mix=False, weather_option=0):
        self._routes_file = routes_file
        self._scenarios_file = scenarios_file
        self._configs_list = []

        # retrieve routes
        route_descriptions_list = RouteParser.parse_routes_file(self._routes_file, self._scenarios_file, False, weather_option)
        self.n_routes = 2 * len(route_descriptions_list)

        # todo:设置为可以选择交替，或者不交替
        cnt = 0
        for i, config in enumerate(route_descriptions_list):
            config.index = cnt
            config.scene_difficulty = scene_difficulty
            self._configs_list.append(copy.copy(config))
            cnt += 1
            config.index = cnt
            config.scene_difficulty = (scene_difficulty if mix is False else random.choice([0, 1, 2]))
            self._configs_list.append(copy.copy(config))
            cnt += 1

    def peek(self):
        return True

    def next(self):
        """
        随机选择路线
        """
        route_index = np.random.randint(0, self.n_routes)
        return self._configs_list[route_index]

