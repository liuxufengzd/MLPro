import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

_MODEL_PATH = "deep_learning/projects/ANN/model.pth"


def create_dataset() -> tuple[TensorDataset, TensorDataset, int, int]:
    data = pd.read_csv("deep_learning/projects/ANN/data.csv")
    x_train = data.iloc[:, :-1].astype(np.float32)
    y_train = data.iloc[:, -1].astype(np.int64)
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train, y_train, test_size=0.2, random_state=88, stratify=y_train
    )

    # Standardization
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_validation = scaler.transform(x_validation).astype(np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train),  # share the same memory
        torch.tensor(y_train.values),
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(x_validation),
        torch.tensor(y_validation.values),
    )
    return train_dataset, validation_dataset, x_train.shape[1], len(np.unique(y_train))


class ANN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
    ):
        assert len(hidden_dims) > 0, "Hidden dimensions must be a non-empty list"
        super().__init__()
        self.layers = nn.ModuleList()

        # Each hidden block: Linear -> Batch Normalization -> ReLU -> Dropout
        dims = [input_dim] + hidden_dims
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            self.layers.append(
                nn.Sequential(
                    # The bias is redundant because BatchNorm has its own shift
                    nn.Linear(in_dim, out_dim, bias=False),
                    # BatchNorm：一般每层都加BatchNorm(输出层不加)，但Dropout只在容易过拟合的层加
                    # nn.BatchNorm1d(out_dim),
                    nn.ReLU(),
                )
            )
        self.output_layer = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)


def train(
    model: nn.Module,
    train_dataset: TensorDataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    momentum: float = 0,
    use_adam: bool = False,
) -> None:
    # drop_last: BatchNorm fails on a batch with a single sample in training mode
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    criterion = nn.CrossEntropyLoss()  # Contain the softmax function internally
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    else:
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    for epoch in range(epochs):
        total_loss, batch_num = 0, 0
        for x, y in train_loader:
            model.train()
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_size
            batch_num += batch_size
        print(f"Epoch {epoch + 1}, Loss: {total_loss / batch_num}")

    # save the model to the local file
    torch.save(model.state_dict(), _MODEL_PATH)


def validate(model: nn.Module, validation_dataset: TensorDataset) -> None:
    model.load_state_dict(torch.load(_MODEL_PATH))
    validation_loader = DataLoader(validation_dataset, batch_size=100, shuffle=False)
    correct = 0
    for x, y in validation_loader:
        model.eval()
        y_pred = model(x)
        y_pred = torch.argmax(y_pred, dim=1)
        correct += (y_pred == y).sum()
    print(f"Accuracy: {correct / len(validation_dataset)}")


if __name__ == "__main__":
    # Define the hyperparameters
    epochs = 100
    batch_size = 32
    learning_rate = 1e-4
    hidden_dims = [256, 128]
    use_adam = True

    # Create the dataset
    train_dataset, validation_dataset, input_dim, output_dim = create_dataset()

    # Train the model
    model = ANN(input_dim, output_dim, hidden_dims)
    train(
        model,
        train_dataset,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        use_adam=use_adam,
    )
    validate(model, validation_dataset)
