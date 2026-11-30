"""
CNN for CIFAR10 dataset

优化思路：
1. 增加卷积核数量（输出通道数）
2. 增加卷积层数
3. 增加全连接层数
4. 调整learning rate，batch size等超参数
5. 使用不同的优化器
6. 使用不同的激活函数
...
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset


def create_dataset():
    train_dataset = CIFAR10(
        root="deep_learning/projects/CNN/data",
        train=True,
        download=True,
        transform=ToTensor(),
    )
    test_dataset = CIFAR10(
        root="deep_learning/projects/CNN/data",
        train=False,
        download=True,
        transform=ToTensor(),
    )
    return train_dataset, test_dataset


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=0
        )
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=128, kernel_size=3, stride=1, padding=0
        )
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # 输入图像的尺寸为32*32，经过两次卷积和池化后，特征图(feature map)的尺寸为6*6
        self.fc1 = nn.Linear(in_features=128 * 6 * 6, out_features=2048)
        self.fc2 = nn.Linear(in_features=2048, out_features=1024)
        self.output = nn.Linear(in_features=1024, out_features=10)

        self.dropout = nn.Dropout(p=0.5)  # avoid overfitting

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 卷积和池化操作
        x = self.maxpool1(torch.relu(self.conv1(x)))
        x = self.maxpool2(torch.relu(self.conv2(x)))  # [batch_size, 16, 6, 6]

        # 将特征图展平，作为全连接层的输入. -1 表示自动计算维度
        x = x.reshape(x.size(0), -1)  # [batch_size, 16 * 6 * 6]

        # 全连接层操作.只能处理2维数据，所以需要将特征图展平
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)

        return self.output(x)


def train(
    model: nn.Module,
    train_dataset: TensorDataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        total_loss, batch_num = 0, 0
        for x, y in train_loader:
            model.train()
            y_pred = model(x)
            loss = criterion(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_size
            batch_num += batch_size
        print(f"Epoch {epoch + 1}, Loss: {total_loss / batch_num}")

    torch.save(model.state_dict(), "deep_learning/projects/CNN/model.pth")


def validate(model: nn.Module, test_dataset: TensorDataset) -> None:
    test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)
    total_correct = 0
    for x, y in test_loader:
        model.eval()
        y_pred = model(x)
        total_correct += (torch.argmax(y_pred, dim=-1) == y).sum()

    print(f"Accuracy: {total_correct / len(test_dataset) * 100}%")


if __name__ == "__main__":
    epochs = 10
    batch_size = 8
    learning_rate = 1e-4

    train_dataset, test_dataset = create_dataset()
    model = CNN()
    train(
        model,
        train_dataset,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    validate(model, test_dataset)
