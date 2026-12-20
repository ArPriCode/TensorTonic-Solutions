import math
import torch


def layer_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, correction=0)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    return gamma * x_norm + beta


def multi_head_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W_q: torch.Tensor,
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    W_o: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    batch, q_len, d_model = Q.shape
    k_len = K.shape[1]
    d_k = d_model // num_heads

    Q_proj = (Q @ W_q).reshape(batch, q_len, num_heads, d_k).transpose(1, 2)
    K_proj = (K @ W_k).reshape(batch, k_len, num_heads, d_k).transpose(1, 2)
    V_proj = (V @ W_v).reshape(batch, k_len, num_heads, d_k).transpose(1, 2)

    scores = (Q_proj @ K_proj.transpose(-2, -1)) / math.sqrt(d_k)
    attn_weights = torch.softmax(scores, dim=-1)
    heads = attn_weights @ V_proj

    concat = heads.transpose(1, 2).reshape(batch, q_len, d_model)
    return concat @ W_o


def feed_forward(
    x: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    hidden = torch.relu(x @ W1 + b1)
    return hidden @ W2 + b2


def encoder_block(
    x: torch.Tensor,
    W_q: torch.Tensor,
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    W_o: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    gamma1: torch.Tensor,
    beta1: torch.Tensor,
    gamma2: torch.Tensor,
    beta2: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    attended = multi_head_attention(x, x, x, W_q, W_k, W_v, W_o, num_heads)
    z = layer_norm(x + attended, gamma1, beta1)
    ff_out = feed_forward(z, W1, b1, W2, b2)
    return layer_norm(z + ff_out, gamma2, beta2)