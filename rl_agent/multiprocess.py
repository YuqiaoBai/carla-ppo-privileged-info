"""
与多进程有关的类文件,在外部调用
"""

import torch
import torch.multiprocessing as mp


class SharedGradBuffers:
    """
    所有进程之间共享的梯度buffers
    """
    def __init__(self, model_list, device):
        self.grads = {}
        self.counter = Counter()
        self.lock = mp.Lock()
        for model_name in model_list:
            model = model_list[model_name]
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.grads[model_name + '_' + name + '_grad'] = torch.zeros(p.size()).share_memory_().to(device)
        self.device = device

    def add_gradient(self, model_list):
        with self.lock:
            for model_name in model_list:
                model = model_list[model_name]
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.grads[model_name + '_' + name + '_grad'] += p.grad.data.to(self.device)
            self.counter.increment()

    def average_gradient(self):
        counter_num = self.counter.get()
        for name, grad in self.grads.items():
            self.grads[name] /= counter_num

    def print_gradient(self):
        for name, grad in self.grads.items():
            print(name, self.grads[name].mean())

    def reset(self):
        self.counter.reset()
        for name, grad in self.grads.items():
            self.grads[name].fill_(0)


class Counter:
    """
    进程之间共享的计数器
    """

    def __init__(self, val=True):
        self.val = mp.Value("i", 0)
        self.lock = mp.Lock()

    def get(self):
        return self.val.value

    def increment(self):
        self.lock.acquire()
        self.val.value += 1
        self.lock.release()

    def reset(self):
        self.val.value = 0


class WorkerSwitch:
    """
    主进程控制子进程的开关
    """

    def __init__(self, val=True):
        self.val = mp.Value("b", False)
        self.lock = mp.Lock()

    def get(self):
        return self.val.value

    def reset(self):
        self.val.value = False

    def switch(self):
        with self.lock:
            self.val.value = (not self.val.value)
