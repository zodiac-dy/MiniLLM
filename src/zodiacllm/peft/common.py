from __future__ import annotations

import torch
from torch.utils.data import Dataset


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ToySentimentDataset(Dataset):
    def __init__(self, vocab_size: int = 2000, seq_len: int = 64, size: int = 2000, pos_token: int = 5, neg_token: int = 6):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.size = size
        self.pos_token = pos_token
        self.neg_token = neg_token

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        x = torch.randint(10, self.vocab_size, (self.seq_len,), dtype=torch.long)
        label = torch.randint(0, 2, (1,), dtype=torch.long).item()
        positions = torch.randperm(self.seq_len)[:4]
        x[positions] = self.pos_token if label == 1 else self.neg_token
        return x, label