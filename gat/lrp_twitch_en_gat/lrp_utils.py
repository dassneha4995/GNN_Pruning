import torch
import torch.nn.functional as F

def get_lin_weight(conv, in_dim, device=None):
    for name, p in conv.named_parameters():
        if p.dim() == 2 and p.shape[1] == in_dim:
            return p.detach().to(device) if device is not None else p.detach()
    for attr in ("lin", "lin_l", "lin_r", "fc", "root"):
        if hasattr(conv, attr):
            a = getattr(conv, attr)
            if hasattr(a, "weight") and a.weight.dim() == 2 and a.weight.shape[1] == in_dim:
                return a.weight.detach().to(device) if device is not None else a.weight.detach()
    raise RuntimeError(f"Could not find linear weight for conv (in_dim={in_dim}).")


def compute_lrp_gat(model, data, device=torch.device('cpu'), eps=1e-6):
    """
    Compute a simple LRP-style relevance for a 2-layer GAT with single heads.
    Returns: R_input tensor of shape [num_nodes, num_features]
    """
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    # Extract weights robustly
    W1 = get_lin_weight(model.conv1, data.x.shape[1], device)
    W2 = get_lin_weight(model.conv2, h1.shape[1], device)

    R_out = out.clone().detach()

    N = data.num_nodes

    # Layer2: distribute R_out back to hidden units via attention-weighted contributions
    with torch.no_grad():
        _, attn2 = model.conv2(h1, data.edge_index, return_attention_weights=True)
    edge_index_e, alpha = attn2
    alpha = alpha.squeeze(-1) if alpha.dim() > 1 else alpha

    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2

    src_idx = edge_index_e[0]
    tgt_idx = edge_index_e[1]
    hidden = h1.shape[1]

    h1_src = h1[src_idx]
    # [E, out, hidden] where out == z2.shape[1]
    C2_edges = (h1_src.unsqueeze(1) * W2.unsqueeze(0)) * alpha.unsqueeze(1).unsqueeze(2)

    Z2_nodes = z2_activated + eps
    Z2_for_edge = Z2_nodes[tgt_idx]
    R_out_tgt = R_out[tgt_idx]
    delta2_tgt = delta2[tgt_idx]

    contrib_edge_to_src_per_out_per_hidden = (C2_edges / (Z2_for_edge.unsqueeze(-1))) * R_out_tgt.unsqueeze(-1) * delta2_tgt.unsqueeze(-1)
    contrib_edge_to_src_per_hidden = contrib_edge_to_src_per_out_per_hidden.sum(dim=1)

    R_hidden_raw = torch.zeros((N, hidden), device=device)
    R_hidden_raw.index_add_(0, src_idx, contrib_edge_to_src_per_hidden)

    # Scale to conserve relevance
    scale2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale2

    # Layer1: distribute R_hidden back to input features
    with torch.no_grad():
        _, attn1 = model.conv1(data.x, data.edge_index, return_attention_weights=True)
    edge_index_e1, alpha1 = attn1
    alpha1 = alpha1.squeeze(-1) if alpha1.dim() > 1 else alpha1

    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1

    src_idx1 = edge_index_e1[0]
    tgt_idx1 = edge_index_e1[1]

    x_src = data.x[src_idx1]
    # [E1, hidden, in_feats]
    C1_edges = (x_src.unsqueeze(1) * W1.unsqueeze(0)) * alpha1.unsqueeze(1).unsqueeze(2)

    Z1_nodes = z1_activated + eps
    Z1_for_edge = Z1_nodes[tgt_idx1]
    R_hidden_tgt = R_hidden[tgt_idx1]
    delta1_tgt = delta1[tgt_idx1]

    contrib_edge_to_src_per_hidden_per_infeat = (C1_edges / (Z1_for_edge.unsqueeze(-1))) * R_hidden_tgt.unsqueeze(-1) * delta1_tgt.unsqueeze(-1)
    contrib_edge_to_src_per_infeat = contrib_edge_to_src_per_hidden_per_infeat.sum(dim=1)

    in_feats = data.x.shape[1]
    R_input_raw = torch.zeros((N, in_feats), device=device)
    R_input_raw.index_add_(0, src_idx1, contrib_edge_to_src_per_infeat)

    scale1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale1

    # Normalize per-node while keeping global sum
    node_sums = R_input.sum(dim=1, keepdim=True)
    total = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total / (R_input.sum() + eps))

    return R_input
