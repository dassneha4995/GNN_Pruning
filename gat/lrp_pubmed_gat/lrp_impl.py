import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
import os

# 1. Load PubMed dataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_path = os.path.join(os.getcwd(), "PubMed")
dataset = Planetoid(root=dataset_path, name="PubMed")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")

# 2. Define GAT (same architecture shape as before)
class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        # use concat=False so output dims match hidden/out sizes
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
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)   # compatibility
        return z1, h1, z2, out


model = GAT(dataset.num_node_features, 64, dataset.num_classes).to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)  # z2 = logits pre-softmax

# 3. Extract GAT linear weights (robust across torch_geometric versions)
def _get_gat_weight(conv, expected_in=None, expected_out=None):
    """
    Robustly find a 2D linear weight matrix inside a GATConv instance.
    Tries: state_dict entries, named_parameters, and common attribute names.
    If a candidate is transposed relative to expected shape, it will be transposed.
    """
    # Helper to check/transpose candidate to expected shape
    def _maybe_fix_shape(tensor):
        if expected_out is None or expected_in is None:
            return tensor
        a, b = tensor.shape
        if a == expected_out and b == expected_in:
            return tensor
        if a == expected_in and b == expected_out:
            return tensor.t()
        return None

    # 1) look in state_dict for 2D tensors
    sd = getattr(conv, 'state_dict', lambda: {})()
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.dim() == 2:
            fixed = _maybe_fix_shape(v)
            if fixed is not None:
                return fixed.detach().to(device)

    # 2) look through named_parameters
    for name, param in conv.named_parameters(recurse=True):
        if param.dim() == 2:
            fixed = _maybe_fix_shape(param)
            if fixed is not None:
                return fixed.detach().to(device)

    # 3) fallback: try common attribute names
    candidates = [
        "lin_l",
        "lin_src",
        "lin",
        "lin_weight",
        "weight",
    ]
    for name in candidates:
        if hasattr(conv, name):
            attr = getattr(conv, name)
            # If it's a Linear module
            if isinstance(attr, torch.nn.Linear):
                fixed = _maybe_fix_shape(attr.weight)
                if fixed is not None:
                    return fixed.detach().to(device)
            # If it's a parameter tensor
            if isinstance(attr, torch.nn.Parameter) or torch.is_tensor(attr):
                fixed = _maybe_fix_shape(attr)
                if fixed is not None:
                    return fixed.detach().to(device)
            # If it's list-like, try first element
            try:
                first = attr[0]
                if isinstance(first, torch.nn.Linear):
                    fixed = _maybe_fix_shape(first.weight)
                    if fixed is not None:
                        return fixed.detach().to(device)
                if isinstance(first, torch.nn.Parameter) or torch.is_tensor(first):
                    fixed = _maybe_fix_shape(first)
                    if fixed is not None:
                        return fixed.detach().to(device)
            except Exception:
                pass

    # 4) as a last resort, pick any 2D parameter and try to orient it sensibly
    for name, param in conv.named_parameters(recurse=True):
        if param.dim() == 2:
            a, b = param.shape
            if expected_in is not None and b == expected_in:
                return param.detach().to(device)
            if expected_in is not None and a == expected_in:
                return param.t().detach().to(device)
            return param.detach().to(device)

    raise AttributeError("Cannot find a suitable 2D linear weight in conv")


W1 = _get_gat_weight(model.conv1, expected_in=data.num_node_features, expected_out=64)  # [hidden_dim, in_dim]
W2 = _get_gat_weight(model.conv2, expected_in=64, expected_out=dataset.num_classes)  # [out_dim, hidden_dim]

# 4. Initialize relevance (robust)
# Use softmax over classes per node to obtain positive relevance distribution
R_out = F.softmax(z2, dim=1)  # shape [N, out_dim], sum per node = 1, total sum = N
eps = 1e-9  # small stabilizer

# 5. LRP: Output → Hidden (Layer 2)
print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f} (should equal number of nodes)")

# Compute contribution tensor C2[n, out_feat, hidden_dim] = h1[n, hidden_dim] * W2[out_feat, hidden_dim]
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)  # [N, out_dim, hidden_dim]
# Consider only positive contributions for stable decomposition
C2_pos = torch.clamp(C2, min=0.0)

# Denominator: sum over hidden_dim of positive contributions (per node & out_feat)
Z2 = C2_pos.sum(dim=2)  # shape [N, out_dim]
Z2 = Z2 + eps  # avoid zero division

# Propagate relevance: distribute R_out (per out_feat) back to hidden_dim
# (C2_pos / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) -> shape [N, out_dim, hidden_dim]
R_hidden_raw = ((C2_pos / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1)).sum(dim=1)  # sum over out_dim -> [N, hidden_dim]

print(f"R_hidden_raw sum before normalization: {R_hidden_raw.sum().item():.6f}")

# Normalize to preserve relevance sum
scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor for Layer 2: {scale_factor2:.6f}")
print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")

# 6. LRP: Hidden → Input (Layer 1)
print("\n=== Layer 1 Analysis ===")
print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)  # [N, hidden_dim, in_feats]
C1_pos = torch.clamp(C1, min=0.0)
Z1 = C1_pos.sum(dim=2)  # [N, hidden_dim]
Z1 = Z1 + eps

# Distribute hidden relevance back to input features
R_input_raw = ((C1_pos / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1)).sum(dim=1)  # [N, in_feats]

print(f"R_input_raw sum before normalization: {R_input_raw.sum().item():.6f}")

# Normalize to preserve relevance sum
scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"Scale factor for Layer 1: {scale_factor1:.6f}")
print(f"R_input sum after normalization: {R_input.sum().item():.6f}")

# 7. Normalize per node while preserving total relevance
node_sums = R_input.sum(dim=1, keepdim=True)  # shape [N,1]
total_relevance = R_input.sum()  # scalar

# Avoid dividing by zero for isolated/zero-sum rows
R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / (R_input.sum() + eps))

# 8. Export Relevance Matrix
df = pd.DataFrame(R_input.cpu().numpy())
out_fname = "pubmed_relevance_scores_vectorized_gat.csv"
df.to_csv(out_fname, index=True)

print(f"\n Saved relevance scores to '{out_fname}'")
print("Shape:", R_input.shape)
print("Rows = nodes, Columns = features")

# 9. Conservation Check
R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Total relevance before (Output Layer): {R_out_sum:.6f}")
print(f"Total relevance after  (Input Layer) : {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

if not torch.isfinite(torch.tensor(R_in_sum)):
    print(" Warning: R_input contains non-finite values.")
if diff < 1.0:
    print(" Relevance is CONSERVED (difference < 1)")
else:
    print(" Relevance is NOT conserved (difference >= 1)")
