import torch

lr = 0.01
x = torch.ones(2, 5)
y = torch.zeros(2, 3)
w = torch.randn(5, 3, requires_grad=True)

criterion = torch.nn.MSELoss()
loss = criterion(x @ w, y)

print(f"initial loss: {loss}, w: {w}")

for i in range(100):
    # clear gradient
    if w.grad is not None:
        w.grad.zero_()

    # compute gradient
    loss.backward()

    # update weights
    w.data -= lr * w.grad

    # compute loss
    loss = criterion(x @ w, y)

    print(f"iteration {i + 1}, loss: {loss}, w: {w}")

print(f"final loss: {loss}, w: {w}")
