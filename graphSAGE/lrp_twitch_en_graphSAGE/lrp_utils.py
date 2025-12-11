import torch
import torch.nn.functional as F
import pandas as pd


def compute_lrp_for_graphsage(model, data, device="cpu", eps=1e-6, save_csv_path=None):
    """
    Compute an approximate LRP relevance matrix for a 2-layer GraphSAGE model.

    This implementation approximates SAGEConv's contributions by summing
    `lin_l` and `lin_r` weights and then applying the same LRP propagation
    used in the original GCN code. It returns the input-level relevance
    matrix of shape [num_nodes, num_features].

    Args:
        model: PyTorch model with `conv1` and `conv2` attributes (SAGEConv).
        data: torch_geometric Data object with `x` and `edge_index`.
        device: torch.device or string.
        eps: small epsilon for numerical stability.
        save_csv_path: optional path to save the relevance matrix as CSV.

    Returns:
        R_input: tensor of shape [num_nodes, num_features]
        R_out: output relevance tensor (z2 activations after model forward).
    """
    model = model.to(device)
    data = data.to(device)
    model.eval()

    with torch.no_grad():
        # forward pass
        # assumed forward returns z1, h1, z2, out (same API as lrp_impl)
        try:
            z1, h1, z2, out = model(data.x, data.edge_index)
        except Exception:
            # If model returns only out, try to reconstruct intermediate values
            out = model(data.x, data.edge_index)
            raise RuntimeError("Model forward must return (z1,h1,z2,out) for LRP.")

    # extract weights: combine lin_l and lin_r
    W1_l = model.conv1.lin_l.weight.detach().to(device)
    W1_r = model.conv1.lin_r.weight.detach().to(device)
    W1 = W1_l + W1_r

    W2_l = model.conv2.lin_l.weight.detach().to(device)
    W2_r = model.conv2.lin_r.weight.detach().to(device)
    W2 = W2_l + W2_r

    R_out = out.clone().detach()

    # Layer 2 LRP
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    # C2 shape reasoning: h1 [N, H], W2 [out_feats, H] -> unsqueeze to [N,1,H] * [1,out_feats,H]
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1 LRP
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per-node while keeping global relevance constant
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    if save_csv_path is not None:
        df = pd.DataFrame(R_input.cpu().numpy())
        df.to_csv(save_csv_path, index=True)

    return R_input, R_out
