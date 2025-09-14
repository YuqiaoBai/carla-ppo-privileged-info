import os
import sys
# 这部分必须放在前面
# 在主函数中加入python包的目录（sys.path是加载python包的路径）和设置环境变量（os.environ是设置环境变量）
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla')
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg')
sys.path.append('rl_env/leaderboard')
sys.path.append('rl_env/scenario_runner')
sys.path.append('rl_agent/perception_model/config_file')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 设置执行程序的gpuid

import time
import torch.multiprocessing as mp
from utils.meta.config import Config
from rl_agent.test_worker import test_worker
from utils.tools import check_exist


def main(processes):
    '''设定multiprocessing启动进程的方式'''
    mp.set_start_method('spawn')

    '''解析参数文件'''
    all_config = Config.fromfile("rl_agent/config_files/test_multi_process_config.py")

    '''创建本次测试的根目录：测试目录/日期/时间'''
    path = all_config.root_path
    local_time = str(time.strftime("%m-%d/%H-%M", time.localtime()))
    path = os.path.join(path, local_time)
    check_exist(path)
    all_config.root_path = path

    '''初始化所有子进程，并开启所有子进程'''
    for rank in range(all_config.num_processes):
        son_process = mp.Process(target=test_worker,
                                 args=(rank, all_config))
        son_process.start()
        processes.append(son_process)

    '''开始测试'''
    while True:
        '''遍历每一个子进程，如果子进程已经终止（结束），创建新的进程继续运行'''
        for rank, process in enumerate(processes):
            if process.exitcode is not None:
                process = mp.Process(target=test_worker,
                                     args=(rank, all_config))
                process.start()
                processes[rank] = process  # 将进程添加到全部进程列表processes中


# 使用多进程进行测试，使用ctrl+c结束程序
if __name__ == '__main__':
    processes = []
    try:
        main(processes)
    except KeyboardInterrupt:
        for t in processes:
            t.terminate()
        print('\nCancelled by user. Bye!')
