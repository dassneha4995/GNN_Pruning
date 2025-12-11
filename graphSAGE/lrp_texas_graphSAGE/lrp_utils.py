import torch
import torch.nn.functional as F


def get_conv_weight(conv, data=None, device="cpu"):
    if hasattr(conv, 'lin_l') and hasattr(conv.lin_l, 'weight'):
        return conv.lin_l.weight.detach().to(device)
    if hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
        return conv.lin.weight.detach().to(device)
    for name, p in conv.named_parameters():
        if 'weight' in name and p.dim() == 2:
            return p.detach().to(device)
    out_ch = getattr(conv, 'out_channels', None)
    in_ch = getattr(conv, 'in_channels', None)
    if out_ch is None or in_ch is None:
        if data is not None:
            in_ch = data.num_node_features
            out_ch = data.num_node_features
        else:
            in_ch = out_ch = 1
    return torch.zeros((out_ch, in_ch), device=device)


def compute_lrp_graphsage(model, data, device=torch.device("cpu"), eps=1e-6):
    """Compute LRP-style input relevance for a 2-layer GraphSAGE model.

    Returns: R_input (num_nodes x num_features) tensor on CPU
    """
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = get_conv_weight(model.conv1, data=data, device=device)
    W2 = get_conv_weight(model.conv2, data=data, device=device)

    R_out = out.clone().detach()

    # Layer 2: output -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2_activated)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden -> input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1_activated)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node (keep total relevance constant)
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu()
