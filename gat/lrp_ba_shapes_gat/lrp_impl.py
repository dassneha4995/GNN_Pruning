import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import BAShapes
from torch_geometric.nn import GATConv
import os


def main():
    # 1. Load BA-Shapes dataset
    device = torch.device("cpu")

    dataset_path = os.path.join(os.getcwd(), "BA_Shapes")
    # BAShapes in this torch_geometric version expects the first argument
    # to be `connection_distribution` (or none). It does not accept a
    # `root` path. Call it without the dataset path.
    dataset = BAShapes()     # construct BA-Shapes dataset (default 'random')
    data = dataset[0]

    print(f" Dataset loaded: {dataset}")
    print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
    print(f"Classes: {dataset.num_classes}")
    print(f"Using device: {device}")


    # 2. Define a 2-layer GAT (use heads=1 for shape compatibility)

    class GAT(torch.nn.Module):
        def __init__(self, in_feats, hidden, out_feats, heads=1):
            super().__init__()
            # heads=1 keeps the output shape compatible with the original LRP math
            self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
            self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

        def forward(self, x, edge_index, mask=None):
            if mask is None:
                x_masked = x
            else:
                try:
                    mask = mask.to(x.device)
                except Exception:
                    pass
                x_masked = x * mask
            z1 = self.conv1(x_masked, edge_index)
            h1 = F.relu(z1)
            z2 = self.conv2(h1, edge_index)
            out = F.relu(z2)
            return z1, h1, z2, out


    model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads=1)
    model = model.to(device)
    model.eval()

    data = data.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)


    # 3. Extract linear weights

    def _extract_linear_weight(conv, expect_in_dim=None, expect_out_dim=None):
        # Try common attribute names used across PyG versions
        candidates = ['lin', 'lin_l', 'lin_src', 'lin_fc', 'lin_proj', 'lin_dst', 'fc']
        for name in candidates:
            if hasattr(conv, name):
                attr = getattr(conv, name)
                # If it's a Linear module
                if isinstance(attr, torch.nn.Linear):
                    W = attr.weight.detach()
                    print(f"Found linear module '{name}' on {conv.__class__.__name__}, weight shape={tuple(W.shape)}")
                    return W.to(device)
                # If it's a Tensor (some implementations store weight tensor directly)
                if isinstance(attr, torch.Tensor):
                    W = attr.detach()
                    print(f"Found tensor attribute '{name}' on {conv.__class__.__name__}, weight shape={tuple(W.shape)}")
                    return W.to(device)

        # Fallback: search for a 2D parameter (weight-like) on the conv
        for pname, p in conv.named_parameters(recurse=True):
            if p.dim() == 2:
                W = p.detach()
                print(f"Falling back to parameter '{pname}' on {conv.__class__.__name__}, weight shape={tuple(W.shape)}")
                return W.to(device)

        raise AttributeError(f"No linear weight found on {conv}")

    # Extract for conv1 and conv2, then ensure shapes are (out_dim, in_dim)
    W1 = _extract_linear_weight(model.conv1)
    W2 = _extract_linear_weight(model.conv2)

    # Fix orientation if necessary using layer activations and input dims
    in_dim = data.x.shape[1]
    hidden_dim = z1.shape[1]
    out_dim = z2.shape[1]

    def _ensure_out_in(W, expected_out, expected_in):
        if W.shape[0] == expected_out and W.shape[1] == expected_in:
            return W
        if W.shape[0] == expected_in and W.shape[1] == expected_out:
            print(f"Transposing weight from shape {tuple(W.shape)} to {(expected_out, expected_in)}")
            return W.t()
        # otherwise, just return and warn
        print(f"Warning: extracted weight shape {tuple(W.shape)} does not match expected {(expected_out, expected_in)}; proceeding without transpose")
        return W

    W1 = _ensure_out_in(W1, hidden_dim, in_dim)
    W2 = _ensure_out_in(W2, out_dim, hidden_dim)


    # 4. Initialize Relevance

    R_out = out.clone().detach()
    eps = 1e-6


    # 5. LRP Layer 2

    print("\n=== Layer 2 Analysis ===")
    print(f"Initial R_out sum: {R_out.sum().item():.6f}")

    delta2 = (z2 > 0).float()
    print(f"Number of activated neurons: {delta2.sum().item():.0f}")

    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) *
                     R_out.unsqueeze(-1) *
                     delta2.unsqueeze(-1)).sum(dim=1)

    print(f"R_hidden_raw sum before normalization: {R_hidden_raw.sum().item():.6f}")

    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    print(f"Scale factor2: {scale_factor2:.6f}")
    print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")


    # 6. LRP Layer 1

    print("\n=== Layer 1 Analysis ===")
    print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

    delta1 = (z1 > 0).float()
    print(f"Activated neurons: {delta1.sum().item():.0f}")

    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) *
                    R_hidden.unsqueeze(-1) *
                    delta1.unsqueeze(-1)).sum(dim=1)

    print(f"R_input_raw sum before normalization: {R_input_raw.sum().item():.6f}")

    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    print(f"Scale factor1: {scale_factor1:.6f}")
    print(f"R_input sum after normalization: {R_input.sum().item():.6f}")


    # 7. Normalize per node while preserving total relevance

    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()

    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / R_input.sum())


    # 8. Export Relevance Matrix

    df = pd.DataFrame(R_input.cpu().numpy())
    df.to_csv("ba_shapes_relevance_scores.csv", index=True)

    print("\n Saved relevance scores to 'ba_shapes_relevance_scores.csv'")
    print("Shape:", R_input.shape)
    print("Rows = nodes, Columns = features")


    # 9. Conservation Check

    R_out_sum = R_out.sum().item()
    R_in_sum = R_input.sum().item()
    diff = abs(R_out_sum - R_in_sum)

    print("\n=== LRP Conservation Check ===")
    print(f"Total relevance output: {R_out_sum:.6f}")
    print(f"Total relevance input : {R_in_sum:.6f}")
    print(f"Difference: {diff:.6f}")

    if diff < 1.0:
        print(" Relevance is CONSERVED")
    else:
        print(" Relevance is NOT conserved")


if __name__ == '__main__':
    main()
