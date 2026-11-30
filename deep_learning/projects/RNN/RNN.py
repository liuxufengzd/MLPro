import jieba
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
import torch


def build_vocab() -> tuple[list[str], dict[str, int], list[int]]:
    unique_tokens, all_tokens = [], []
    for line in open("deep_learning/projects/RNN/lyrics.txt", "r", encoding="utf-8"):
        tokens = jieba.lcut(line)
        all_tokens.append(tokens)
        for token in tokens:
            if token not in unique_tokens:
                unique_tokens.append(token)

    token_to_idx = {token: idx for idx, token in enumerate(unique_tokens)}
    corpus_idx = []
    for tokens in all_tokens:
        corpus_idx.extend([token_to_idx[token] for token in tokens])
        corpus_idx.append(token_to_idx[" "])

    return unique_tokens, token_to_idx, corpus_idx


class LyricsDataset(Dataset):
    def __init__(self, corpus_idx: list[int], seq_len: int):
        self.corpus_idx = corpus_idx
        self.seq_len = seq_len  # 决定了每个训练样本包含多少个连续的 token，也决定了一次 forward 中 RNN 展开的时间步数量
        self.token_count = len(corpus_idx)  # 语料的 token 总数
        self.number = self.token_count - self.seq_len

    def __len__(self):
        # DataLoader 只会用 0 到 len(dataset) - 1 之间的 idx 调用 __getitem__
        return self.number

    def __getitem__(self, idx):
        start = min(max(0, idx), self.token_count - self.seq_len - 1)
        end = start + self.seq_len
        x = self.corpus_idx[start:end]
        y = self.corpus_idx[start + 1 : end + 1]

        return torch.tensor(x), torch.tensor(y)


class RNN(nn.Module):
    def __init__(
        self, token_count: int, embedding_dim: int, hidden_dim: int, num_layers: int = 1
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # 初始化一个维度为 [token_count, embedding_dim] 的可训练权重矩阵，每一行代表一个 token 的 embedding vector
        # 调用 self.embedding(inputs) 时，根据 inputs 中的 token index 查询对应的 embedding vector，并按照原有输入维度组织成 Tensor 返回
        # Embedding vector 初始时随机生成，通过反向传播和优化器不断更新，从而学习 token 之间的语义关系且适合当前任务的向量表示
        self.embedding = nn.Embedding(token_count, embedding_dim)

        # 初始化RNN层, nonlinearity默认为'tanh'
        # weight_ih_l0 torch.Size([hidden_dim, embedding_dim])
        # weight_hh_l0 torch.Size([hidden_dim, hidden_dim])
        # bias_ih_l0 torch.Size([hidden_dim])
        # bias_hh_l0 torch.Size([hidden_dim])
        self.rnn = nn.RNN(embedding_dim, hidden_dim, num_layers)

        # RNN 产生的 hidden state 是对当前及历史输入信息的抽象表示，并不是对词汇表中各个 token 的预测结果
        # 需要通过 Linear 层将 hidden state 映射到 vocabulary 空间
        self.output = nn.Linear(hidden_dim, token_count)

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # inputs: [batch_size, seq_len]
        # embeddings: [batch_size, seq_len, embedding_dim]
        embeddings = self.embedding(inputs)

        # hidden: [num_layers, batch_size, hidden_dim]
        # 同一个 batch 中的两条序列可以并行计算，但每条序列内部的时间步必须串行计算。所有 RNN 单元共享相同的权重参数
        # output: 最后一层在所有时间步的 hidden state，[seq_len, batch_size, hidden_dim]
        # hidden: 所有 RNN 层在最后一个时间步的 hidden state，[num_layers, batch_size, hidden_dim]
        output, hidden = self.rnn(embeddings.transpose(0, 1), hidden)

        # 为何要reshape？ 将 [seq_len, batch_size, hidden_dim] 转换为 [seq_len * batch_size, hidden_dim]，以便于后续的线性变换
        output = self.output(output.reshape(-1, output.shape[-1]))
        return output, hidden

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim)


def train(
    model: RNN,
    dataset: Dataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            # 最后一个 batch 可能不足 batch_size，按实际 batch 大小初始化 hidden
            hidden = model.init_hidden(x.size(0))
            y_pred, hidden = model(x, hidden)
            # [batch_size, seq_len] -> [seq_len, batch_size] -> [seq_len * batch_size]
            y = torch.transpose(y, 0, 1).reshape(shape=(-1,))
            # CrossEntropyLoss 要求的正是这种「差一维」的输入格式
            # y_pred: [seq_len * batch_size, token_count]
            # y: [seq_len * batch_size]
            # 对第 i 个位置：
            # 取出 y_pred[i]，这是长度为 token_count 的向量，做 softmax 得到概率分布
            # 用 y[i] 这个整数当下标，取出正确 token 对应的概率
            # 取负对数：loss_i = -log(prob[y[i]])
            # 最后对 N 个位置求平均。
            loss = criterion(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader)}")

    torch.save(model.state_dict(), "deep_learning/projects/RNN/model.pth")


def predict(start_token: str, sentence_length: int) -> str:
    unique_tokens, token_to_idx, _ = build_vocab()
    token_count = len(token_to_idx)
    model = RNN(token_count=token_count, embedding_dim=128, hidden_dim=256)
    model.load_state_dict(torch.load("deep_learning/projects/RNN/model.pth"))
    hidden = model.init_hidden(1)

    # 将起始token转换为token_to_idx中的索引
    token_idx = token_to_idx[start_token]

    generated_sentence = [token_idx]

    for _ in range(sentence_length):
        y_pred, hidden = model(torch.tensor([[token_idx]]), hidden)
        token_idx = torch.argmax(y_pred)
        generated_sentence.append(token_idx)
    return "".join([unique_tokens[idx] for idx in generated_sentence])


if __name__ == "__main__":
    epochs = 10
    batch_size = 128
    learning_rate = 0.001
    seq_len = 16
    embedding_dim = 128
    hidden_dim = 256

    # 构建词汇表和训练数据集
    _, token_to_idx, corpus_idx = build_vocab()
    token_count = len(token_to_idx)
    train_dataset = LyricsDataset(corpus_idx, seq_len)

    # 初始化模型
    model = RNN(
        token_count=token_count, embedding_dim=embedding_dim, hidden_dim=hidden_dim
    )

    # 训练模型
    train(model, train_dataset, epochs, batch_size, learning_rate)

    # 生成歌词
    start_token = "想"
    sentence_length = 100
    generated_sentence = predict(start_token, sentence_length)
    print(generated_sentence)
