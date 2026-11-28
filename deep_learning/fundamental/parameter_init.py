import torch.nn as nn

"""
参数初始化目的：
1. 防止梯度消失或爆炸
3. 提高模型的收敛速度
4. 打破对称性
"""

"""
参数初始化方法：
无法打破对称性：固定值初始化
可以打破对称性：
1. 均匀分布初始化
2. 正态分布初始化
3. Xavier初始化
4. Kaiming初始化

初始化方法选择：
激活函数Relu，LeakyRelu, PRelu：Kaiming初始化
非Relu：Xavier初始化
浅层网络：均匀或正态
"""

# 固定值初始化
linear = nn.Linear(5, 3)
nn.init.constant_(linear.weight, 1)
nn.init.constant_(linear.bias, 1)
print(linear.weight.data)
print(linear.bias.data)

# 全0初始化
linear = nn.Linear(5, 3)
nn.init.zeros_(linear.weight)
nn.init.zeros_(linear.bias)
print(linear.weight.data)
print(linear.bias.data)

# 全1初始化
linear = nn.Linear(5, 3)
nn.init.ones_(linear.weight)
nn.init.ones_(linear.bias)
print(linear.weight.data)
print(linear.bias.data)

# 均匀分布初始化(0-1)
linear = nn.Linear(5, 3)
nn.init.uniform_(linear.weight)
nn.init.uniform_(linear.bias)
print(linear.weight.data)
print(linear.bias.data)

# 正态分布初始化(均值为0，方差为1)
linear = nn.Linear(5, 3)
nn.init.normal_(linear.weight)
nn.init.normal_(linear.bias)
print(linear.weight.data)
print(linear.bias.data)

# Kaiming初始化: for ReLU, LeakyReLU, PReLU
linear = nn.Linear(5, 3)
# U(-sqrt(6/fan_in), sqrt(6/fan_in))
nn.init.kaiming_uniform_(linear.weight)
print(linear.weight.data)
# N(0, std), std = sqrt(2/fan_in)
nn.init.kaiming_normal_(linear.weight)
print(linear.weight.data)

# Xavier初始化: for tanh, sigmoid
linear = nn.Linear(5, 3)
# U(-sqrt(6/(fan_in + fan_out)), sqrt(6/(fan_in + fan_out)))
nn.init.xavier_uniform_(linear.weight)
print(linear.weight.data)
# N(0, std), std = sqrt(2/(fan_in + fan_out))
nn.init.xavier_normal_(linear.weight)
print(linear.weight.data)
