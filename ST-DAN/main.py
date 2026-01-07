import torch
from train import train
from test import test

if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    torch.multiprocessing.set_sharing_strategy('file_system')

    # 训练流程
    train()

    # 测试流程
    test()