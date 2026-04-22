import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class CBOWDataset(Dataset):
    def __init__(self, contexts, targets, device):
        self.contexts = torch.tensor(contexts, dtype=torch.long, device=device)    # (N, C)
        self.targets = torch.tensor(targets, dtype=torch.long, device=device)      # (N, 1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.contexts[idx], self.targets[idx]
    
class CBOW(nn.Module):
    def __init__(self, vocab_size, emb_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.output = nn.Linear(emb_dim, vocab_size)

    def forward(self, context_idxs):
        emb = self.embedding(context_idxs)      # (B, C, D)
        emb = emb.mean(dim=1)                   # (B, D)
        logits = self.output(emb)               # (B, V)
        return logits