import torch

def full_attention_residual(
    embedding: torch.Tensor,
    previous_outputs: torch.Tensor,
    pseudo_query: torch.Tensor,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """
    Returns a dictionary containing retrieved representations and depth-attention weights.
    """
    dtype = embedding.dtype
    device = embedding.device

    emb = embedding.unsqueeze(0)
    if previous_outputs.numel() == 0:
        sources = emb
    else:
        sources = torch.cat([emb, previous_outputs.to(dtype=dtype, device=device)], dim=0)

    rms = torch.sqrt(torch.mean(sources.pow(2), dim=-1, keepdim=True) + eps)
    normalized_keys = sources / rms

    query = pseudo_query.to(dtype=dtype, device=device)
    scores = torch.sum(normalized_keys * query, dim=-1)

    attention_weights = torch.softmax(scores, dim=0)
    retrieved_representation = torch.sum(attention_weights.unsqueeze(-1) * sources, dim=0)

    return {
        "retrieved_representation": retrieved_representation,
        "attention_weights": attention_weights,
    }