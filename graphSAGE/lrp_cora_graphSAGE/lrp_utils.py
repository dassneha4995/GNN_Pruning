import torch
import pandas as pd


def compute_lrp(model, data, device=None, eps=1e-6, mask=None):
    """Compute input-level relevance scores for GraphSAGE (2-layer) model.

    Returns: R_input tensor (num_nodes, num_features)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(x, edge_index, mask=mask)

    # Extract linear weights
    W1 = model.conv1.lin_l.weight.detach().to(device)
    W2 = model.conv2.lin_l.weight.detach().to(device)

    R_out = out.clone().detach()

    # Layer 2: Output <- Hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: Hidden <- Input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node and preserve total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input


def save_relevance_csv(R_input, filename="cora_relevance_scores_vectorized.csv"):
    df = pd.DataFrame(R_input.cpu().numpy())
    df.to_csv(filename, index=True)
