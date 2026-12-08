from torch import nn
from src.model.attention import Attention
from src.model.ffn import FFN


class Block(nn.Module):
    def __init__(self, d_model, intermediate_size, n_heads, n_kv_heads, max_len, rope_base):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = Attention(d_model, n_heads, n_kv_heads, max_len, rope_base)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.ffn = FFN(d_model, intermediate_size)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
