"""
学习率衰减策略：可以通过指定间隔的方式来手动控制学习率的变化
1. 固定步长衰减：
   step_size: 步长（多少个epoch衰减一次）
   gamma: 衰减系数（lr新 = lr旧 * gamma）
2. 指定衰减间隔 milestones: 指定在哪些epoch后衰减
3. 指数衰减：gamma: 衰减系数（lr新 = lr旧 * gamma）

总结：
1. 固定步长衰减（StepLR）
   优点：实现简单，只需两个超参数；学习率呈阶梯状下降，每个阶段内保持恒定，训练过程直观、易于复现
   缺点：衰减时机固定，与模型实际收敛情况无关；step_size 和 gamma 依赖经验调参；
        学习率突变可能引起损失短暂波动
   适用：对训练过程不太了解时的基线方案

2. 指定间隔衰减（MultiStepLR）
   优点：可以按训练的不同阶段灵活安排衰减时机（如前期大步长快速下降、后期小步长精细调整），比 StepLR 更可控
   缺点：milestones 需要人工指定，依赖对损失曲线的先验观察，通常要先跑一遍或参考已有经验；
        换数据集或模型后往往需要重新设定；同样存在学习率突变的问题
   适用：已大致了解损失在哪些 epoch 进入平台期的任务

3. 指数衰减（ExponentialLR）
   优点：学习率每个 epoch 连续平滑下降，没有突变；只有 gamma 一个超参数
   缺点：对 gamma 非常敏感，前期下降很快、后期趋近于 0（如 gamma=0.95 时，约 90 个 epoch 后学习率不足初始值的 1%），
        gamma 偏小会导致学习率过早变得太小，模型尚未收敛就难以继续更新
   适用：希望学习率平滑变化、训练轮数不太多的任务
"""

import torch
import torch.optim as optim
import matplotlib.pyplot as plt


def demo():
    # 1. 定义变量和损失函数
    lr, epochs, iteration = 0.1, 200, 10
    y_true = torch.tensor([1.0], dtype=torch.float)
    x = torch.tensor([1.0], dtype=torch.float)
    w = torch.tensor([1.0], requires_grad=True, dtype=torch.float)

    # 2. 定义优化器
    optimizer = optim.SGD([w], lr=lr, momentum=0.9)
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    # scheduler = optim.lr_scheduler.MultiStepLR(
    #     optimizer, milestones=[50, 125, 175], gamma=0.5
    # )
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

    # 3. 训练模型
    lr_list, epoch_list = [], []
    for epoch in range(epochs):
        for _ in range(iteration):
            y_pred = w * x
            loss = (y_pred - y_true) ** 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        lr_list.append(scheduler.get_last_lr())
        epoch_list.append(epoch)
        scheduler.step()

    # 4. 绘制学习率变化曲线
    plt.plot(epoch_list, lr_list)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.show()


if __name__ == "__main__":
    demo()
