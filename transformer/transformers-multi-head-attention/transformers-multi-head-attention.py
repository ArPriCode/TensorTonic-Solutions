import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    batch, seq_len, d_model = Q.shape
    d_k = d_model // num_heads

    q = (Q @ W_q).reshape(batch, -1, num_heads, d_k).transpose(1, 2)
    k = (K @ W_k).reshape(batch, -1, num_heads, d_k).transpose(1, 2)
    v = (V @ W_v).reshape(batch, -1, num_heads, d_k).transpose(1, 2)

    scores = (q @ k.transpose(-2, -1)) / (d_k ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    heads = weights @ v

    concat = heads.transpose(1, 2).reshape(batch, -1, d_model)
    return concat @ W_o