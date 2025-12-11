import argparse
import os
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            mask = mask.to(x.device)
            x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


def map_dataset_name(name: str):
    # Accept some common aliases and map to PyG Amazon dataset names
    name_lower = name.lower()
    if name_lower in ("amazonpc", "amazon_pc", "computers", "computer"):
        return "Computers"
    if name_lower in ("amazonphoto", "photo", "photos"):
        return "Photo"
    # default passthrough
    return name


def run_lrp(dataset_name: str, out_csv: str, device: torch.device):
    mapped = map_dataset_name(dataset_name)
    dataset_path = os.path.join(os.getcwd(), f"Amazon{mapped}")
    print(f"Loading dataset '{mapped}' into: {dataset_path}")
    dataset = Amazon(root=dataset_path, name=mapped)
    data = dataset[0]

    print(f" Dataset loaded: {dataset}")
    print(f" Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
    print(f" Using device: {device}")

    model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)
    model.eval()

    data = data.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    # Extract weights
    W1 = model.conv1.lin.weight.detach().to(device)  # shape (hidden, in_feats)
    W2 = model.conv2.lin.weight.detach().to(device)  # shape (out_feats, hidden)

    # Initialize relevance at output (use post-activation)
    R_out = out.clone().detach()
    eps = 1e-6

    # Layer 2: propagate R_out -> R_hidden
    print("\n=== Layer 2 Analysis ===")
    print(f"Initial R_out sum: {R_out.sum().item():.6f}")

    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2

    Z2 = z2_activated + eps
    # C2 shape: (num_nodes, out_feats, hidden)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    # Propagate relevance: sum over output neurons j
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1)).sum(dim=1)

    # Normalize to conserve total relevance
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")

    # Layer 1: propagate R_hidden -> R_input
    print("\n=== Layer 1 Analysis ===")
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1

    Z1 = z1_activated + eps
    # C1 shape: (num_nodes, hidden, in_feats)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

    # Propagate relevance: sum over hidden neurons k
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1)).sum(dim=1)

    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    print(f"R_input sum after normalization: {R_input.sum().item():.6f}")

    # Per-node normalization: ensure each node's feature relevances are normalized
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()

    R_input = R_input / (node_sums + eps)
    # Scale back to maintain global total relevance
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    # Save CSV
    cols = [f"feat_{i}" for i in range(R_input.shape[1])]
    df = pd.DataFrame(R_input.cpu().numpy(), columns=cols)
    df.index.name = "node_id"
    df.to_csv(out_csv, index=True)

    print(f"\n Saved relevance scores to '{out_csv}'")
    print("Shape:", R_input.shape)

    # Conservation check
    R_out_sum = R_out.sum().item()
    R_in_sum = R_input.sum().item()
    diff = abs(R_out_sum - R_in_sum)

    print("\n=== LRP Conservation Check ===")
    print(f"Output Layer Relevance: {R_out_sum:.6f}")
    print(f"Input Layer  Relevance: {R_in_sum:.6f}")
    print(f"Difference: {diff:.6f}")

    print("Relevance CONSERVED" if diff < 1e-3 else "Relevance NOT conserved")


def main():
    parser = argparse.ArgumentParser(description="LRP on Amazon dataset (amazonpc alias supported)")
    parser.add_argument("--dataset", type=str, default="amazonpc", help="Dataset name or alias (amazonpc/computers/photo)")
    parser.add_argument("--out", type=str, default="amazon_relevance_scores.csv", help="Output CSV path")
    parser.add_argument("--device", type=str, default=None, help="Torch device (cpu or cuda)")

    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    run_lrp(args.dataset, args.out, device)


if __name__ == "__main__":
    main()
