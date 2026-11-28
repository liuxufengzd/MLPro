"""
正则化：避免overfitting，提高模型的泛化能力

常用方法：
1. Dropout: 训练时随机丢弃部分神经元，防止过拟合。不为0的神经元输出要除以1-dropout_rate进行放大以保持输出期望不变
    深入理解：
    a) 为何可以避免overfitting：
        - 打破共适应(co-adaptation)：过拟合时，神经元之间往往形成"互相依赖"的组合来记住训练集中的噪声。
          每次前向传播随机丢弃一部分神经元，任何神经元都不能依赖特定的其他神经元存在，
          只能学习在各种"队友"组合下都有用的、更鲁棒的特征
        - 隐式的模型集成(ensemble)：n个神经元有2^n种丢弃方式，每个batch实际训练的是一个不同的子网络，
          这些子网络共享权重。推理时使用完整网络，近似于对大量子网络的预测取平均，
          而平均多个模型可以降低方差(variance)，过拟合正是高方差的表现
        - 相当于注入噪声：对隐藏层输出乘以随机的0/1掩码，等价于一种数据增强，
          模型难以死记硬背某个样本，对输入的微小扰动也更不敏感
        - 限制权重过大：输出不能押注在少数几个神经元上，权重被迫分散，
          效果上类似L2正则化(对线性模型可以证明dropout等价于一种自适应的L2惩罚)
    b) 为何要除以1-dropout_rate(inverted dropout)：
        设丢弃概率为p，神经元输出为a，则丢弃后的期望为(1-p)*a，比原来小。
        训练时除以(1-p)后期望恢复为a，这样推理时不需要做任何缩放，训练和推理的输出尺度一致
    c) 训练与推理的区别：
        只在训练时丢弃(model.train())，推理时不丢弃(model.eval())，使用全部神经元
    d) 使用经验：
        - 丢弃率通常取0.1~0.5，越大正则化越强，过大则会欠拟合
        - 一般放在激活函数之后，多用于参数多、容易过拟合的全连接层
        - 数据量很大或模型本身欠拟合时，dropout反而会降低效果
        
2. Batch Normalization: 训练时对每个batch的输入进行标准化，防止过拟合
    计算公式：y = λ*(x - mean) / (sqrt(var)+eps) + β
    mean: 每个batch的均值
    var: 每个batch的方差
    eps: 防止除以0
    λ: 缩放因子
    β: 平移因子

    深入理解：
    a) 主要作用其实是加速和稳定训练，正则化是它的"副作用"：
        - 每层的输入分布被拉回到均值0、方差1附近，缓解前面层参数更新导致后面层输入分布不断变化的问题
          (internal covariate shift)，也使损失曲面更平滑
        - 因此可以使用更大的学习率，对参数初始化不那么敏感，并缓解梯度消失/爆炸
    b) 为何可以避免overfitting：
        - batch统计量带来的噪声：mean和var是用当前batch算出来的，而不是整个训练集。
          同一个样本在不同epoch会和不同的样本分到同一个batch，因此它被减去的均值、除以的标准差每次都略有不同，
          相当于给每层的输出加了随机扰动。这和dropout注入噪声的原理类似，模型难以死记硬背单个样本
        - 样本之间互相耦合：一个样本的输出依赖同batch的其他样本，模型无法针对某个样本单独拟合
        - 限制激活值的尺度：输出被标准化后，网络不能靠把某些权重或激活值变得很大来拟合噪声
        - 注意：这种正则化效果较弱，并且依赖batch size。batch越小噪声越大、正则化越强，但统计量也越不准；
          batch越大则正则化效果越弱。所以BN不能完全替代dropout、weight decay等方法
    c) 为何需要λ和β：
        强制标准化会限制网络的表达能力(例如输入全落在sigmoid的线性区)。
        λ和β是可学习的参数，让网络自己决定最合适的分布，
        极端情况下λ=sqrt(var)、β=mean时可以完全还原标准化之前的输入
    d) 训练与推理的区别：
        - 训练时：使用当前batch的mean和var，同时用momentum更新移动平均
          running_mean = (1 - momentum) * running_mean + momentum * batch_mean
        - 推理时：使用训练期间累积的running_mean和running_var，输出不再依赖同batch的其他样本，结果是确定的
        - 所以推理前必须调用model.eval()，否则batch很小时(比如只有1个样本)结果会不稳定
    e) 使用经验：
        - 通常放在线性层/卷积层之后、激活函数之前，此时该层的bias可以省略(会被减均值抵消，由β代替)
        - BatchNorm2d是对每个通道，在(N, H, W)三个维度上计算mean和var，所以num_features等于通道数
        - batch size太小时统计量不准，可改用LayerNorm或GroupNorm
"""

import torch
import torch.nn as nn


def dropout():
    x = torch.randint(0, 10, size=(1, 4), dtype=torch.float)
    print(f"x: {x}")
    hidden = nn.Linear(4, 5)
    s = hidden(x)
    print(f"sum: {s}")
    output = torch.relu(s)
    print(f"output: {output}")

    # 使用dropout
    dropout = nn.Dropout(0.5)  # 50%的概率神经元在训练时被丢弃
    output = dropout(output)
    print(f"output: {output}")


def batch_normalization_2d():
    input_2d = torch.randint(0, 10, size=(1, 2, 3, 4), dtype=torch.float)
    print(f"input_2d: {input_2d}")
    # num_features: 输入特征数，即通道数
    # eps: 防止除以0
    # momentum: 动量，用于计算移动平均值和方差
    # affine: 是否可学习变换参数(λ和β)进行缩放和平移
    batch_norm = nn.BatchNorm2d(num_features=2, eps=1e-5, momentum=0.1, affine=True)
    output = batch_norm(input_2d)
    print(f"output: {output}")


def batch_normalization_1d():
    input_1d = torch.randint(0, 10, size=(2, 2), dtype=torch.float)
    print(f"input_1d: {input_1d}")

    linear = nn.Linear(2, 4)
    l1 = linear(input_1d)
    print(f"l1: {l1}")

    batch_norm = nn.BatchNorm1d(num_features=4, eps=1e-5, momentum=0.1, affine=True)
    l2 = batch_norm(l1)
    print(f"l2: {l2}")


if __name__ == "__main__":
    batch_normalization_1d()
