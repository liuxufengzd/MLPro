"""
梯度下降：W新=W旧-学习率*梯度
问题：
1. 遇到平缓区域（梯度接近0），梯度下降缓慢
2. 可能遇到鞍点（梯度为0，训练停止或困在局部最优解而无法跳出）
3. 仅考虑当前梯度，容易受到随机梯度波动的影响，产生震荡
4. 所有参数使用相同的基础学习率，无法根据各参数的梯度历史自适应调整

如何解决？
动态调整参数更新方向
动量法（Momentum）：
   公式：St = β*St-1 + (1-β)*Gt
   其中，St-1是历史指数移动加权结果，Gt是当前梯度，β是动量因子，通常取 0.9，值越大，对历史梯度权重越大，数据越平缓
    梯度更新公式：Wt = Wt-1 - lr*St，其中lr是学习率

动态调整有效学习率
Adagrad：
   公式：St = St-1 + Gt^2 = sum(Gt^2)
   其中，St-1是历史梯度平方的累加，Gt是当前梯度
   梯度更新公式：Wt = Wt-1 - lr/(sqrt(St)+ε)*Gt，其中lr是学习率，ε是防止分母为0的常数，通常取 1e-10
   随着训练不断进行，有效学习率单调不增，所以学习率可能过小，导致模型还没有达到最优点，参数就已经很难继续更新

RMSprop（AdaGrad的改进）：
   公式：St = α*St-1 + (1-α)*Gt^2
   其中，St-1是历史梯度平方的累加，Gt是当前梯度，α是衰减系数，通常取 0.99，值越大，对历史梯度权重越大，数据越平缓
   梯度更新公式：Wt = Wt-1 - lr/(sqrt(St)+ε)*Gt，其中lr是学习率，ε是防止分母为0的常数，通常取 1e-8


同时调整参数更新方向和学习率lr
Adam（Momentum+RMSprop）：
   公式：
        mt = β1*mt-1 + (1-β1)*Gt
        vt = β2*vt-1 + (1-β2)*Gt^2
        
        mt_hat = mt/(1-β1^t)
        vt_hat = vt/(1-β2^t)
   其中，mt是历史梯度的一阶矩的累加，vt是历史梯度二阶矩的累加，Gt是当前梯度，β1和β2是衰减系数，通常取0.9和0.999，值越大，对历史梯度权重越大，数据越平缓
   梯度更新公式：Wt = Wt-1 - lr/(sqrt(vt_hat)+ε)*mt_hat，其中lr是学习率，ε是防止分母为0的常数，通常取 1e-8


总结：
从本质上来说，梯度下降的优化一直围绕两个核心问题展开：
- 往哪个方向走？ Momentum 通过历史梯度改善更新方向。
- 每次走多远？ AdaGrad 和 RMSProp 通过历史梯度平方调整有效学习率。
而 Adam 同时解决这两个问题，并通过 Bias Correction 缓解训练初期的估计偏差。这就是 Adam 算法的核心设计思想。


如何选择优化器？
1. 简单和较小的模型：Momentum
2. 复杂和较大的模型：Adam
3. 处理稀疏数据或者文本数据：Adagrad, RMSprop
"""

import torch
import torch.optim as optim


def optimizer():
    w = torch.tensor([1.0], requires_grad=True, dtype=torch.float)
    criterion = ((w**2) / 2).sum()  # Gt = w

    # optimizer = optim.SGD([w], lr=0.01, momentum=0.9)
    # optimizer = optim.Adagrad([w], lr=0.01)
    # optimizer = optim.RMSprop([w], lr=0.01, alpha=0.99)
    optimizer = optim.Adam([w], lr=0.01, betas=(0.9, 0.999))

    # 计算梯度：梯度清零+反向传播+参数更新
    optimizer.zero_grad()
    criterion.backward()
    optimizer.step()

    print(f"w: {w}, gradient: {w.grad}")


if __name__ == "__main__":
    optimizer()
