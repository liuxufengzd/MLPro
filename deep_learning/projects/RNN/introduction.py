"""
# RNN（Recurrent Neural Network）

循环神经网络，用于处理具有顺序关系或上下文依赖的序列数据，如文本、语音、时间序列等。

核心思想：通过隐藏状态（Hidden State）传递历史信息，使当前时间步的计算能够利用之前时间步的信息。

## 1. Embedding 层（可选）

实现词嵌入（Word Embedding）功能，将离散的 token 转换为连续的稠密向量。

- 输入：Token ID
- 输出：Embedding 向量
- 输出维度：input_size

对于股票价格等连续数值数据，可以不使用 Embedding 层。

## 2. RNN 层

实现序列数据处理和上下文特征提取功能。

上一时刻的隐藏状态 + 当前时刻的输入 → 当前时刻的隐藏状态

公式：

h_t = tanh(W_ih @ x_t + W_hh @ h_(t-1) + b_h)

其中（忽略 batch 维度）：

- h_t：当前时刻的隐藏状态，shape: (hidden_size,)
- h_(t-1)：上一时刻的隐藏状态，shape: (hidden_size,)
- x_t：当前时刻的输入，shape: (input_size,)
- W_ih：输入权重矩阵，shape: (hidden_size, input_size)
- W_hh：隐藏状态权重矩阵，shape: (hidden_size, hidden_size)
- b_h：隐藏状态偏置，shape: (hidden_size,)

PyTorch 实际上将 b_h 拆分为 bias_ih 和 bias_hh。

同一个 RNN 层在每一个时间步使用相同的权重 W_ih、W_hh 和偏置，即权重共享。不同 RNN 层拥有各自独立的参数。

重要参数：

- input_size：每个时间步输入的特征维度。
- hidden_size：每个时间步隐藏状态的维度。
- sequence_length：RNN 沿着时间轴展开的长度，即每条序列包含的时间步数量。
- num_layers：RNN 沿着网络深度方向堆叠的层数。
- batch_size：同时处理的独立序列数量。

sequence_length 和 num_layers 是两个独立的概念。

输入与输出（默认 batch_first=False，单向 RNN）：

- x：输入序列，shape: (sequence_length, batch_size, input_size)
- h0：初始隐藏状态，shape: (num_layers, batch_size, hidden_size)
- h_all：最后一层所有时间步的隐藏状态，shape: (sequence_length, batch_size, hidden_size)
- h_last：所有层最后一个时间步的隐藏状态，shape: (num_layers, batch_size, hidden_size)

## 3. 全连接层（Linear Layer）

将 RNN 提取的隐藏状态映射到目标输出空间，用于分类、回归或下一个 token 预测等任务。

公式：

y_t = W_hy @ h_t + b_y

其中：

- h_t：当前时刻的隐藏状态，shape: (hidden_size,)
- W_hy：输出权重矩阵，shape: (output_size, hidden_size)
- b_y：输出偏置，shape: (output_size,)
- y_t：线性输出，shape: (output_size,)，在分类任务中称为 logits。

如果每个时间步使用同一个全连接层，则 W_hy 和 b_y 在不同时间步之间共享。

## 4. 输出激活函数（根据任务选择）

- 多类别分类：Softmax
- 二分类或多标签分类：Sigmoid（常见方案）
- 回归任务：通常不使用输出激活函数

Softmax 公式：

p_t = softmax(y_t)

将 logits 转换为概率分布，使各类别的概率之和为 1。

注意：使用 PyTorch 的 CrossEntropyLoss 时，直接传入 logits，无须提前执行 Softmax。

为什么需要多层 RNN？
和普通深度神经网络一样，多层 RNN 的目的是进行更深层次的特征提取。

以自然语言为例，可以直观地理解为：
网络层	可能学习到的特征
Embedding	单词的语义特征
RNN 第1层	局部上下文、词语之间的关系
RNN 第2层	句子结构、语义关系
RNN 第3层	更抽象的上下文语义
Linear	根据提取的特征进行预测

当然，这些特征是模型自主学习的，并不是人为指定每一层必须学习什么。

总结：
- sequence_length 决定每一层 RNN 处理序列的长度。
- num_layers 决定序列特征被多少层 RNN 逐层加工。
- 横向传递的目的是保留历史信息。
- 纵向传递的目的是提取更深层的特征。
所以，多层 RNN 本质上就是在普通深度神经网络的纵向特征提取机制上，增加了横向的历史信息传递机制。

计算顺序：1时间步的1层RNN -> 1时间步的2层RNN -> 2时间步的1层RNN -> 2时间步的2层RNN -> ...
参数	   第一层	 第二层
input_size	128	    256
hidden_size	256     256
W_ih	(256, 128)	(256, 256)
W_hh	(256, 256)	(256, 256)
b_h	    (256,)	    (256,)
"""

import jieba
import torch.nn as nn
import torch


def embedding():
    text = "北京东奥的进度已经过半，不少外国运动员在完成自己的比赛后踏上归途。"
    words = jieba.lcut(text)

    embedding_layer = nn.Embedding(num_embeddings=len(words), embedding_dim=10)

    for i, word in enumerate(words):
        embedding = embedding_layer(torch.tensor(i))
        print(word, embedding)


def rnn():
    rnn = nn.RNN(
        input_size=128, hidden_size=256, num_layers=1
    )  # tanh activation function

    # 输入：(sequence_length, batch_size, input_size)
    # Batch 之间可以并行计算，时间步之间则存在前后依赖关系
    x = torch.randn(5, 32, 128)

    # 初始隐藏状态：(num_layers, batch_size, hidden_size)
    # batch中每个序列都有独立记忆
    h0 = torch.zeros(size=(1, 32, 256))

    h_all, h_last = rnn(x, h0)
    print(h_all.shape, h_last.shape)  # [5, 32, 256], [1, 32, 256]


if __name__ == "__main__":
    embedding()
