import torch


def kda_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay_logits: torch.Tensor,
    write_strength: torch.Tensor,
    output_gate_logits: torch.Tensor,
    output_projection: torch.Tensor,
    initial_state: torch.Tensor,
    g_min: float = -5.0,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """
    Returns a dictionary containing sequence outputs and the final recurrent state.
    """
    B, S, H, D_k = query.shape
    D_v = value.shape[-1]

    state = initial_state.clone()
    outputs = []

    for t in range(S):
        q_t = query[:, t]
        k_t = key[:, t]
        v_t = value[:, t]
        z_t = decay_logits[:, t]
        beta_t = write_strength[:, t]
        if beta_t.ndim == 2:
            beta_t = beta_t.unsqueeze(-1).unsqueeze(-1)
        elif beta_t.ndim == 3:
            beta_t = beta_t.unsqueeze(-1)
        g_t = output_gate_logits[:, t]

        alpha_t = torch.exp(g_min * torch.sigmoid(z_t))

        decayed_state = alpha_t.unsqueeze(-1) * state
        k_dot_s = torch.einsum("bhk,bhkv->bhv", k_t, decayed_state)
        erase = beta_t * k_t.unsqueeze(-1) * k_dot_s.unsqueeze(-2)
        write = beta_t * k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
        state = decayed_state - erase + write

        o_tilde = torch.einsum("bhkv,bhk->bhv", state, q_t)
        rms = torch.sqrt(torch.mean(o_tilde * o_tilde, dim=-1, keepdim=True) + eps)
        o_norm = o_tilde / rms
        o_gated = o_norm * torch.sigmoid(g_t)

        m_t = o_gated.reshape(B, H * D_v)
        out_t = torch.matmul(m_t, output_projection.transpose(0, 1))
        outputs.append(out_t)

    return {
        "outputs": torch.stack(outputs, dim=1),
        "final_state": state,
    }