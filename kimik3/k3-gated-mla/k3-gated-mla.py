import math
import torch

def gated_mla(
    hidden_states: torch.Tensor,
    query_projection: torch.Tensor,
    latent_down_projection: torch.Tensor,
    key_up_projection: torch.Tensor,
    value_up_projection: torch.Tensor,
    output_gate_projection: torch.Tensor,
    output_projection: torch.Tensor,
    num_heads: int,
    causal: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Returns a dictionary containing gated attention output and the latent key-value cache.
    """
    batch_size, seq_len, model_dim = hidden_states.shape
    head_dim = model_dim // num_heads

    # 1. Projections and latent cache
    q = hidden_states @ query_projection.T
    latent_cache = hidden_states @ latent_down_projection.T
    k = latent_cache @ key_up_projection.T
    v = latent_cache @ value_up_projection.T

    # 2. Split into (B, H, S, D_h)
    q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    # 3. Scaled dot-product attention
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    if causal:
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=hidden_states.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

    attn_weights = torch.softmax(scores, dim=-1)
    context = attn_weights @ v

    # 4. Merge heads back to (B, S, D)
    context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, model_dim)

    # 5. Apply channel gate and output projection
    gate = torch.sigmoid(hidden_states @ output_gate_projection.T)
    output = (gate * context) @ output_projection.T

    return {
        "output": output,
        "latent_cache": latent_cache,
    }