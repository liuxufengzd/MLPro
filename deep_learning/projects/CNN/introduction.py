"""
CNN（卷积神经网络，Convolutional Neural Network）介绍：
CNN是一种特殊的神经网络，主要用于图像识别和处理。
CNN的结构：
1. 卷积层（Convolutional Layer）：卷积层是CNN的核心层，主要用于提取图像的特征。
    - 卷积核（Kernel）：对于2D C通道的图像，卷积核一般为A*A*C，其中A为卷积核的宽度，高度，可以理解为一个3D矩阵。
      参数计算方式：(A*A*C+1) * N ，其中N为卷积核的数量，即输出通道数。A*A*C 为卷积核的参数，1为偏置项的参数。
2. 池化层（Pooling Layer）：池化层主要用于降维，降低计算量，保留主要特征，池化不会改变通道数，只改变特征图的尺寸。
    - 最大池化（Max Pooling）：取最大值，保留主要特征，常用
    - 平均池化（Average Pooling）：取平均值
3. 全连接层（Fully Connected Layer）：全连接层主要用于将卷积层和池化层的输出进行分类。
特征图（Feature Map）：特征图是卷积层输出的结果，主要用于表示图像的特征
    计算方式： N = (W - F + 2P) / S + 1
    N：特征图的尺寸（Number），即特征图的数量
    W：输入图像的尺寸（Width），即输入图像的宽度
    F：卷积核的尺寸（Filter），即卷积核的大小
    P：填充的尺寸（Padding），即在输入图像的周围填充0，可以使得输入图像的尺寸和输出图像的尺寸相同，防止信息丢失
    S：步长的尺寸（Stride），即卷积核每次移动的步长
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def demo():
    img = plt.imread(
        "deep_learning/projects/CNN/data/image.jpg"
    )  # [height, width, channels]
    img = torch.tensor(img, dtype=torch.float)
    img = img.permute(2, 0, 1)  # [channels, height, width]
    img = img.unsqueeze(0)  # [1, channels, height, width]

    # create a convolutional layer
    # in_channels: the number of channels in the input image
    # out_channels: the number of channels in the output image(卷积核的数量)
    # kernel_size: the size of the convolutional kernel
    conv = nn.Conv2d(in_channels=3, out_channels=4, kernel_size=3, stride=1, padding=1)
    output = conv(img)

    # create a pooling layer
    # kernel_size: the size of the pooling kernel
    # stride: the stride of the pooling kernel
    # padding: the padding of the pooling kernel
    pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0)
    # pool = nn.AvgPool2d(kernel_size=2, stride=1, padding=0)
    output = pool(output)

    # check the output of the first channel
    img = output[0].permute(1, 2, 0)
    img = img[:, :, 0].detach().numpy()
    plt.imshow(img)
    plt.show()


if __name__ == "__main__":
    demo()
