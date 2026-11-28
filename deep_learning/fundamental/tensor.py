import torch
import numpy as np

# Tensor
t1 = torch.tensor(10)
print(f"tensor: {t1}, type: {type(t1)}")

t2 = torch.tensor([1, 2, 3])
print(f"tensor: {t2}, type: {type(t2)}")

t3 = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(f"tensor: {t3}, type: {type(t3)}")

t4 = torch.FloatTensor([1, 2, 3])
print(f"tensor: {t4}, type: {type(t4)}")

t6 = torch.LongTensor([1, 2, 3])
print(f"tensor: {t6}, type: {type(t6)}")

# ones, zeros, full, ones_like, zeros_like, full_like
t7 = torch.ones(2, 3)
print(f"tensor: {t7}, type: {type(t7)}")

t8 = torch.zeros(2, 3)
print(f"tensor: {t8}, type: {type(t8)}")

t9 = torch.full((2, 3), 10)
print(f"tensor: {t9}, type: {type(t9)}")

t10 = torch.ones_like(t3)
print(f"tensor: {t10}, type: {type(t10)}")

t11 = torch.zeros_like(t3)
print(f"tensor: {t11}, type: {type(t11)}")

t12 = torch.full_like(t3, 10)
print(f"tensor: {t12}, type: {type(t12)}")

# arange, linspace
t13 = torch.arange(0, 10, 2)
print(f"tensor: {t13}, type: {type(t13)}")  # [0, 2, 4, 6, 8]

t14 = torch.linspace(0, 10, 4)
print(f"tensor: {t14}, type: {type(t14)}")  # [ 0.0000,  3.3333,  6.6667, 10.0000]

# rand, randn, randint, rand_like
torch.manual_seed(1)
t15 = torch.rand(2, 3)
print(f"tensor: {t15}, type: {type(t15)}")

t16 = torch.randn(2, 3)  # standard normal distribution
print(f"tensor: {t16}, type: {type(t16)}")

t17 = torch.randint(0, 10, (2, 3))
print(f"tensor: {t17}, type: {type(t17)}")

t18 = torch.rand_like(t15)
print(f"tensor: {t18}, type: {type(t18)}")

# type conversion
t19 = torch.tensor([1, 2, 3], dtype=torch.float32)
t20 = t19.to(torch.int32)
print(f"tensor: {t19}, type: {type(t19)}")
print(f"tensor: {t20}, type: {type(t20)}")

t21 = t20.numpy()  # shared memory
print(f"tensor: {t21}, type: {type(t21)}")

t22 = t20.numpy().copy()  # no shared memory
print(f"tensor: {t22}, type: {type(t22)}")

n1 = np.array([1, 2, 3])
t23 = torch.from_numpy(n1).to(torch.float32)  # shared memory
print(f"tensor: {t23}, type: {type(t23)}")

t24 = torch.tensor(n1)  # no shared memory
print(f"tensor: {t24}, type: {type(t24)}")

# get scalar value
t25 = torch.tensor(1)
print(t25.item())

# sum(), mean(), max(), min(), sqrt(), exp(), log(), log2(), log10()
t26 = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float)
print(t26.sum(dim=0))
print(t26.sum(dim=1))
print(t26**2) # element-wise square

print(t26.sqrt())
print(t26.exp())
print(t26.log())
print(t26.log2())
print(t26.log10())
