import torch
from sklearn.datasets import make_regression
from torch.utils.data import TensorDataset, DataLoader


def create_dataset() -> tuple[torch.Tensor, torch.Tensor, float]:
    x, y, w = make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        random_state=1,
        coef=True,
        bias=10,
    )

    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    return x, y, float(w)


def train(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int = 20,
    lr: float = 0.01,
    epochs: int = 100,
) -> tuple[float, float, list[float]]:
    # 1. Set random seed for reproducibility
    torch.manual_seed(1)

    # 2. Create dataset and data loader
    dataset = TensorDataset(x, y)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    # 3. Create model
    model = torch.nn.Linear(1, 1)

    # 4. Define loss function
    criterion = torch.nn.MSELoss()

    # 5. Define optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # 6. Train model
    losses = []
    for epoch in range(epochs):
        for x_train, y_train in data_loader:
            # Forward propagation
            y_pred = model(x_train)
            loss = criterion(y_pred, y_train)

            # Backward propagation
            optimizer.zero_grad()
            loss.backward()

            # Update parameters
            optimizer.step()

        # 7. Evaluate loss after each epoch
        with torch.no_grad():
            epoch_loss = criterion(model(x), y).item()
        losses.append(epoch_loss)

        print(f"Epoch {epoch + 1:3d}/{epochs}, Loss: {epoch_loss:.4f}")

    # 8. Return trained parameters and loss history
    return model.weight.item(), model.bias.item(), losses


if __name__ == "__main__":
    x, y, original_w = create_dataset()

    trained_w, trained_b, losses = train(x, y)

    print("\nTraining Results:")
    print(f"Original weight: {original_w:.4f}")
    print(f"Trained weight:  {trained_w:.4f}")
    print(f"Trained bias:    {trained_b:.4f}")
