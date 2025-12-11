import torch
import torch.nn.functional as F


def extract_lin_weight(conv):
    """Robustly extract a 2D linear weight tensor from a conv layer."""
    candidates = [
        getattr(conv, 'lin', None),
        getattr(conv, 'lin_l', None),
        getattr(conv, 'lin_src', None),
        getattr(conv, 'lin_r', None),
    ]
    for c in candidates:
        if isinstance(c, torch.nn.Linear):
            return c.weight.detach()
        if isinstance(c, torch.Tensor) and c.dim() == 2:
            return c.detach()
    for k, v in conv.state_dict().items():
        if v.dim() == 2:
            return v.detach()
    raise RuntimeError('Could not find linear weight in conv')


def compute_lrp_gcn(model, data, device=None, eps=1e-6):
    """Compute a simple LRP for a 2-layer GCN (vectorized).

    Returns R_input with shape [num_nodes, num_features].
    The implementation follows the common z-rule: distribute relevance from output activations back to input features.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        # Forward to capture intermediate activations
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        # Assume model.forward returns (z1, h1, z2, out) or just out; try to call accordingly
        out = model(x, edge_index)
        if isinstance(out, tuple) or isinstance(out, list):
            # Expect z1,h1,z2,out
            z1, h1, z2, out = out[0], out[1], out[2], out[3]
        else:
            # If model returns logits only, run hooks not implemented — raise
            raise RuntimeError('Model forward must return intermediate activations: z1,h1,z2,out')

    # Extract linear weights
    W1 = extract_lin_weight(model.conv1).to(device)
    W2 = extract_lin_weight(model.conv2).to(device)

    # Initialize relevance at output: softmax probabilities per class
    R_out = F.softmax(out, dim=1).detach()  # [N, C]

    # Layer2: output -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2

    # Build C2: per-node contributions from hidden -> out via W2
    # C2_full: [N, out_dim, hidden_dim]
    h1_local = h1
    C2_full = (h1_local.unsqueeze(1) * W2.unsqueeze(0))  # [N, out_dim, hidden_dim]

    # Z2 per node per out
    Z2 = z2_activated + eps

    # Distribute R_out across hidden units per node using z-rule
    R_hidden_raw = ((C2_full / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1)).sum(dim=1)  # [N, hidden_dim]

    # Normalize to preserve sum
    scale2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale2

    # Layer1: hidden -> input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1

    C1_full = (data.x.unsqueeze(1) * W1.unsqueeze(0))  # [N, hidden_dim, in_dim]
    Z1 = z1_activated + eps

    R_input_raw = ((C1_full / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1)).sum(dim=1)  # [N, in_dim]

    scale1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale1

    # Per-node normalization (preserve total relevance)
    node_sums = R_input.sum(dim=1, keepdim=True)
    total = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total / (R_input.sum() + eps))

    return R_input.cpu()
