"""Trainable SASRec for source and target histories."""
import torch
from torch import nn


class PointWiseFeedForward(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, 1)
        self.conv2 = nn.Conv1d(dim, dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = torch.relu(self.dropout(self.conv1(x.transpose(1, 2))))
        return x + self.dropout(self.conv2(h)).transpose(1, 2)


class SASRec(nn.Module):
    """HorizonRec causal sequence encoder, returning the final time step."""
    def __init__(self, count, dim=64, length=200, blocks=2, dropout=0.):
        super().__init__()
        self.item_emb = nn.Embedding(count + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(length, dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.attention_layernorms = nn.ModuleList(nn.LayerNorm(dim, eps=1e-8) for _ in range(blocks))
        self.attention_layers = nn.ModuleList(nn.MultiheadAttention(dim, 1, dropout=dropout) for _ in range(blocks))
        self.forward_layernorms = nn.ModuleList(nn.LayerNorm(dim, eps=1e-8) for _ in range(blocks))
        self.forward_layers = nn.ModuleList(PointWiseFeedForward(dim, dropout) for _ in range(blocks))
        self.last_layernorm = nn.LayerNorm(dim, eps=1e-8)

    def forward(self, ids, *, pool=False):
        pos = torch.arange(ids.size(1), device=ids.device)
        valid = ids.ne(0).unsqueeze(-1)
        x = self.emb_dropout(self.item_emb(ids) * self.item_emb.embedding_dim**0.5 + self.pos_emb(pos)) * valid
        causal = pos[None, :] > pos[:, None]
        for norm, attn, fwd_norm, fwd in zip(self.attention_layernorms, self.attention_layers,
                                              self.forward_layernorms, self.forward_layers):
            seq = x.transpose(0, 1)
            q = norm(seq)
            # HorizonRec masks the input and each block output, not the attention keys.
            update, _ = attn(q, seq, seq, attn_mask=causal)
            x = fwd(fwd_norm((q + update).transpose(0, 1))) * valid
        if pool:
            return (self.last_layernorm(x) * valid).sum(1) / valid.sum(1).clamp_min(1)
        return self.last_layernorm(x[:, -1])
