import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Amazon
from torch_geometric.nn import SAGEConv
import os


# 1. Load Amazon Computers dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import os
from typing import Optional, Tuple, Dict

import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.nn import SAGEConv


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if mask is None:
            x_masked = x
        else:
            mask = mask.to(x.device)
            x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # logits
        return z1, h1, z2, out


def _extract_sage_weight(conv_module: torch.nn.Module, device: torch.device) -> torch.Tensor:
    # Handle common internal layouts of SAGEConv across PyG versions
    if hasattr(conv_module, 'lin_l') and hasattr(conv_module, 'lin_r'):
        w_l = conv_module.lin_l.weight.detach()
        w_r = conv_module.lin_r.weight.detach()
        if w_l.shape == w_r.shape:
            W = (w_l + w_r) / 2.0
        else:
            W = w_l
    elif hasattr(conv_module, 'lin') and hasattr(conv_module.lin, 'weight'):
        W = conv_module.lin.weight.detach()
    elif hasattr(conv_module, 'weight'):
        W = conv_module.weight.detach()
    else:
        raise AttributeError('Could not extract weights from SAGEConv (unknown internals)')
    return W.to(device)


def compute_lrp(model: torch.nn.Module, data, device: torch.device = torch.device('cpu'), eps: float = 1e-6,
                save_csv_path: Optional[str] = None) -> Tuple[torch.Tensor, Dict]:
    """Compute (approximate) LRP relevance scores for input features of a 2-layer GraphSAGE.

    Args:
      model: trained or untrained GraphSAGE model with two SAGEConv layers.
      data: torch_geometric.data.Data containing `x`, `edge_index`, and optionally masks.
      device: device to run on.
      eps: small stabilizer for divisions.
      save_csv_path: optional path to write per-node per-feature relevance CSV.

    Returns:
      R_input: (num_nodes, num_features) relevance tensor
      info: dict with summary info (R_out_sum, R_in_sum, diff)
    """
    model = model.to(device)
    model.eval()
    data = data.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = _extract_sage_weight(model.conv1, device)
    W2 = _extract_sage_weight(model.conv2, device)

    R_out = out.clone().detach()

    # Layer 2: output <- hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    # C2 shape: (num_nodes, out_feats, hidden)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden <- input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    # C1 shape: (num_nodes, hidden, in_feats)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Per-node normalization (keep total relevance)
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    info = {
        'R_out_sum': float(R_out.sum().item()),
        'R_in_sum': float(R_input.sum().item()),
        'diff': float(abs(R_out.sum().item() - R_input.sum().item()))
    }

    if save_csv_path is not None:
        df = pd.DataFrame(R_input.cpu().numpy())
        df.to_csv(save_csv_path, index=True)

    return R_input, info


if __name__ == '__main__':
    # Minimal CLI: compute LRP on Amazon Computers with a fresh (untrained) model
    try:
        from torch_geometric.datasets import Amazon
    except Exception:
        raise RuntimeError('torch_geometric not available; run compute_lrp from other scripts')

    device = torch.device('cpu')
    dataset_path = os.path.join(os.getcwd(), 'AmazonComputers')
    dataset = Amazon(root=dataset_path, name='Computers')
    data = dataset[0]

    print(f" Dataset loaded: {dataset}")
    print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
    print(f"Using device: {device}")

    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    model.eval()

    R_input, info = compute_lrp(model, data, device=device, save_csv_path='amazon_computers_relevance_scores.csv')

    print('\n Saved relevance scores to "amazon_computers_relevance_scores.csv"')
    print('Shape:', R_input.shape)
    print('\n=== LRP Conservation Check ===')
    print(f"Output Layer Relevance: {info['R_out_sum']:.6f}")
    print(f"Input Layer  Relevance: {info['R_in_sum']:.6f}")
    print(f"Difference: {info['diff']:.6f}")
    print('Relevance CONSERVED' if info['diff'] < 1 else 'Relevance NOT conserved')
