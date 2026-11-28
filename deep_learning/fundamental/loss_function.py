"""
回归任务：
1. MAE（Mean Absolute Error）：绝对值误差
    公式：MAE = 1/n * sum(|y_true - y_pred|)
    优点：对异常值不敏感
    缺点：在0点处不可导，求导不方便

2. MSE（Mean Squared Error）：平方误差
    公式：MSE = 1/n * sum((y_true - y_pred)^2)
    优点：在0点处可导，求导方便
    缺点：对异常值敏感，容易受到离群点的影响，造成梯度爆炸

3. Smooth L1 Loss：常用
    公式：Smooth L1 Loss = 0.5 * (y_true - y_pred)^2 if |y_true - y_pred| < 1 else |y_true - y_pred| - 0.5
    优点：在0点处可导，求导方便，对异常值不敏感

分类任务：
1. Cross Entropy Loss：交叉熵损失，用于多分类任务（Softmax）
    公式：Cross Entropy Loss = -1/n * sum(y_true * log(y_pred))

2. Binary Cross Entropy Loss：二元交叉熵损失，用于二分类任务（Sigmoid）
    公式：Binary Cross Entropy Loss = -1/n * sum(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred))
求导方便：y_pred - y_true
极大似然估计可推导
"""

import torch
import torch.nn as nn

y_true = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float)
y_pred = torch.tensor([1.0, 1.0, 1.9], dtype=torch.float, requires_grad=True)

# PyTorch 中所有损失函数和网络层都继承自 nn.Module，而 nn.Module 实现了 Python 的 __call__ 魔法方法
# 所以 criterion(y_pred, y_true) 大致等价于 criterion.forward(y_pred, y_true)
criterion = nn.L1Loss()
# criterion = nn.MSELoss()
# criterion = nn.SmoothL1Loss()
loss = criterion(y_pred, y_true)
print(loss)


y_true = torch.tensor([1, 0, 1], dtype=torch.float)
y_pred = torch.tensor([0.3, 0.6, 0.1], dtype=torch.float, requires_grad=True)
criterion = nn.CrossEntropyLoss()
# criterion = nn.BCELoss()
loss = criterion(y_pred, y_true)
print(loss)
