"""
模型有共享模型和私有模型
共享模型是所有进程之间共享的模型。共享模型使用共享梯度buffer中的梯度进行梯度下降。
每个进程的私有模型进行损失计算和反向传播梯度计算。
"""
import math
import os
import sys

# 这部分必须放在前面
# 在主函数中加入python包的目录（sys.path是加载python包的路径）和设置环境变量（os.environ是设置环境变量）
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla')
sys.path.append('/home/g/CARLA_0.9.10.1/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg')
sys.path.append('rl_env/leaderboard')
sys.path.append('rl_env/scenario_runner')
sys.path.append('rl_agent/perception_model/config_file')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 设置执行程序的gpu id

import time
import torch
from torch import nn
import torch.multiprocessing as mp
import torch.optim as optim
import torch.distributed as dist
from utils.meta.config import Config
from rl_agent.models import create_model
from rl_agent.multiprocess import WorkerSwitch, Counter, SharedGradBuffers
from rl_agent.worker import worker
from utils.tools import check_exist


def main(processes):
    '''设定multiprocessing启动进程的方式'''
    mp.set_start_method('spawn')

    '''解析参数文件'''
    all_config = Config.fromfile("rl_agent/config_files/train_config.py")

    '''初始化多GPU训练的进程组'''
    dist.init_process_group('nccl', init_method='env://')

    '''选择当前主进程使用的GPU设备'''
    device_id = dist.get_rank()
    all_config.device = torch.device('cuda:' + str(device_id))

    '''初始化对子进程进行开关控制的类'''
    worker_switch = WorkerSwitch()

    '''初始化对子进程进行计数的计数器'''
    son_compute_done_counter = Counter()  # 这个用来计数子进程运行完一次反向传播计算梯度的个数

    '''初始化同一GPU上进程之间共享的模型字典，将模型加载到相应的GPU中，加载预训练的参数或者从头初始化且进程间广播参数'''
    # 创建一个GPU上的共享模型字典
    _, shared_model_dict = create_model(all_config, load_vae=False)
    # 参数初始化
    # 如果有预训练模型，则两个gpu的共享模型都加载预训练模型参数；如果没有预训练模型，则gpu0先保存初始模型参数，然后gpu1加载gpu0保存的初始化模型参数，实现同步
    if all_config.model_path:
        model_dict = torch.load(all_config.model_path, map_location=all_config.device)
        if 'best_reward' in model_dict:
            del model_dict['best_reward']
        for name in model_dict:
            shared_model_dict[name].load_state_dict(model_dict[name])
        print('共享模型加载预训练策略模型成功')
    else:
        if device_id == 0:
            model_dict = {}
            for _command in range(all_config.command_num):

                model_name = 'steer_encoder_' + str(_command)
                model_dict[model_name] = shared_model_dict[model_name].state_dict()

                model_name = 'throttle_encoder_' + str(_command)
                model_dict[model_name] = shared_model_dict[model_name].state_dict()

                model_name = 'throttle_ppo_' + str(_command)
                model_dict[model_name] = shared_model_dict[model_name].state_dict()

                model_name = 'steer_ppo_' + str(_command)
                model_dict[model_name] = shared_model_dict[model_name].state_dict()

            torch.save(model_dict, all_config.config_model_path)
            dist.barrier()  # gpu0先保存完成初始化模型参数，然后，gpu1进行加载初始化模型参数
        else:
            dist.barrier()  # gpu1等待gpu0保存初始模型参数
            model_dict = torch.load(all_config.config_model_path, map_location=all_config.device)
            for name in model_dict:
                shared_model_dict[name].load_state_dict(model_dict[name])
            print('共享模型进程间同步成功')
    # 将模型放在共享显存中，实现同一GPU进程间的共享
    for model_name in shared_model_dict:
        shared_model_dict[model_name] = shared_model_dict[model_name].share_memory()

    # if device_id == 0:
    #     with open('1.txt', 'w') as f:
    #         for name, model in shared_model_dict.items():
    #             for key, value in model.state_dict().items():
    #                 f.write(key + '\n')
    #                 f.write(str(value) + '\n')
    # else:
    #     with open('2.txt', 'w') as f:
    #         for name, model in shared_model_dict.items():
    #             for key, value in model.state_dict().items():
    #                 f.write(key + '\n')
    #                 f.write(str(value) + '\n')

    '''获取共享模型字典的可优化参数列表, 并初始化优化器，如果存在优化器pth文件，则加载优化器参数'''
    # 获取优化参数列表
    parameter_list_0 = []
    parameter_list_1 = []
    parameter_list_2 = []
    parameter_list_3 = []
    for model_name in shared_model_dict:
        if int(model_name[-1]) == 0:
            parameter_list_0 = parameter_list_0 + list(shared_model_dict[model_name].parameters())
        elif int(model_name[-1]) == 1:
            parameter_list_1 = parameter_list_1 + list(shared_model_dict[model_name].parameters())
        elif int(model_name[-1]) == 2:
            parameter_list_2 = parameter_list_2 + list(shared_model_dict[model_name].parameters())
        elif int(model_name[-1]) == 3:
            parameter_list_3 = parameter_list_3 + list(shared_model_dict[model_name].parameters())
    # 初始化优化器
    # todo：Trick:在Adam优化器中将默认地eps参数1e-8改为了1e-5，stable-baseline默认使用1e-5
    optimizer_0 = optim.Adam(parameter_list_0, lr=all_config.left_lr, eps=1e-5)
    optimizer_1 = optim.Adam(parameter_list_1, lr=all_config.right_lr, eps=1e-5)
    optimizer_2 = optim.Adam(parameter_list_2, lr=all_config.straight_lr, eps=1e-5)
    optimizer_3 = optim.Adam(parameter_list_3, lr=all_config.follow_lr, eps=1e-5)
    # 加载优化器参数
    # if all_config.optimizer_path:
    #     optim_dict = torch.load(all_config.optimizer_path, map_location=all_config.device)
    #     optimizer.load_state_dict(optim_dict)
    #     print('加载预训练优化器参数成功')

    '''初始化共享梯度buffer'''
    shared_grad_buffers = SharedGradBuffers(shared_model_dict, all_config.device)

    '''创建本次训练的目录：根目录/日期/时间'''
    dist.barrier()
    path = all_config.root_path
    local_time = str(time.strftime("%m-%d/%H-%M", time.localtime()))
    path = os.path.join(path, local_time)
    if device_id == 0:
        check_exist(path)
        print('results were saved in {} '.format(path))
    all_config.root_path = path
    # optimizer_file = os.path.join(path, f'optimizer.pth')  # 保存优化器参数的文件目录

    '''初始化一个GPU上的所有子进程，并开启所有子进程'''
    for rank in range(all_config.num_processes[device_id]):
        son_process = mp.Process(target=worker,
                                 args=(device_id, rank, all_config, worker_switch, son_compute_done_counter, shared_model_dict, shared_grad_buffers))
        son_process.start()
        processes.append(son_process)

    '''开始训练'''
    update_number = 0  # 记录网络更新的次数
    old_eposide = 0
    while True:
        '''遍历每一个子进程，如果子进程已经终止（结束），创建新的进程继续运行'''
        for rank, process in enumerate(processes):
            if process.exitcode is not None:
                process = mp.Process(target=worker,
                                     args=(device_id, rank, all_config, worker_switch, son_compute_done_counter, shared_model_dict, shared_grad_buffers))
                process.start()
                processes[rank] = process  # 将进程添加到全部进程列表processes中

        '''当所有的子进程都完成了一轮梯度计算，则使用主进程的共享网络进行一次网络更新'''
        if son_compute_done_counter.get() >= all_config.num_processes[device_id]:
            '''0. 两个GPU之间同步进程'''
            dist.barrier()  # 等待两个gpu中的进程完成写梯度buffer，然后主进程进行梯度的相加

            '''1. 打印更新次数、eposide等信息'''
            update_number += 1
            # 打印时间，避免程序卡死不知道
            current_time = time.strftime('%Y-%m-%d %H:%M:%S')
            eposide = int(update_number / (all_config.ppo_epoch * math.ceil(all_config.num_steps / all_config.mini_batch_size)))
            if device_id == 0:
                print(f"\r{device_id}，当前时间：{current_time}, 网络更新的次数：{update_number}, eposide:{eposide}", end="",  flush=True)

            dist.barrier()  # 同步等待一起进行梯度buffer的求和，进行梯度buffer求和时要保证两个gpu进程同步

            time.sleep(0.1)
            # if device_id == 0:
            #     with open('91.txt', 'w') as f:
            #         for key, value in shared_grad_buffers.grads.items():
            #             f.write(key + '\n')
            #             f.write(str(value) + '\n')
            # else:
            #     with open('92.txt', 'w') as f:
            #         for key, value in shared_grad_buffers.grads.items():
            #             f.write(key + '\n')
            #             f.write(str(value) + '\n')

            '''2. 将两个GPU梯度buffer中的相同梯度进行相加操作，实现所有子进程的梯度进行相加'''
            for name in shared_grad_buffers.grads:
                dist.barrier()  # 等待梯度buffer的求和结束，然后每个gpu的共享模型使用buffer中的梯度进行网络更新
                dist.all_reduce(shared_grad_buffers.grads[name], op=dist.ReduceOp.SUM)

            dist.barrier()  # 同步等待一起进行梯度buffer的求和，进行梯度buffer求和时要保证两个gpu进程同步

            time.sleep(0.1)
            # if device_id == 0:
            #     with open('101.txt', 'w') as f:
            #         for key, value in shared_grad_buffers.grads.items():
            #             f.write(key + '\n')
            #             f.write(str(value) + '\n')
            # else:
            #     with open('102.txt', 'w') as f:
            #         for key, value in shared_grad_buffers.grads.items():
            #             f.write(key + '\n')
            #             f.write(str(value) + '\n')

            '''3. 将优化器的梯度手动清零'''
            optimizer_0.zero_grad()
            optimizer_1.zero_grad()
            optimizer_2.zero_grad()
            optimizer_3.zero_grad()

            '''4. 将模型的梯度设置为共享梯度buffer里面的梯度'''
            for shared_model_name in shared_model_dict:
                shared_model = shared_model_dict[shared_model_name]
                for n, p in shared_model.named_parameters():
                    if p.requires_grad:
                        # 将梯度张量进行复制然后赋值给模型参数中的_grad
                        p._grad = shared_grad_buffers.grads[shared_model_name + '_' + n + '_grad'].clone().detach()

                # Trick: 添加梯度裁剪
                # 防止梯度爆炸， 在optimizer.step()调用之前用
                nn.utils.clip_grad_norm_(shared_model.parameters(), all_config.max_grad_norm)

            '''5. 进行梯度下降，更新参数'''
            optimizer_0.step()
            optimizer_1.step()
            optimizer_2.step()
            optimizer_3.step()
            torch.cuda.empty_cache()

            '''打印两个gpu上的共享模型参数，查看是否同步，测试用'''
            # if eposide % 1 == 0 and eposide != old_eposide:
            #     if device_id == 0:
            #         with open('1.txt', 'w') as f:
            #             for name, model in shared_model_dict.items():
            #                 for key, value in model.state_dict().items():
            #                     f.write(key + '\n')
            #                     f.write(str(value) + '\n')
            #     else:
            #         with open('2.txt', 'w') as f:
            #             for name, model in shared_model_dict.items():
            #                 for key, value in model.state_dict().items():
            #                     f.write(key + '\n')
            #                     f.write(str(value) + '\n')

            '''6. 保存优化器参数,每个eposide保存一次，和保存模型参数的频率一致'''
            # if eposide != old_eposide:
            #     torch.save(optimizer.state_dict(), optimizer_file)
            #     old_eposide = int(eposide)

            '''7. 将共享梯度buffer中的梯度清零'''
            shared_grad_buffers.reset()

            '''8. 将子进程梯度计算完成计数器清零'''
            son_compute_done_counter.reset()

            '''9. 打开子进程，每个子进程开始下一次梯度的计算'''
            worker_switch.switch()


# 使用多进程进行训练，使用ctrl+c结束程序
if __name__ == '__main__':
    processes = []
    try:
        main(processes)
    except KeyboardInterrupt:
        for t in processes:
            t.terminate()
        print('\nCancelled by user. Bye!')
