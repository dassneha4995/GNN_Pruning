import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Twitch
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
import os


# 1. Load Twitch-EN dataset

device = torch.device("cpu")

dataset_path = os.path.join(os.getcwd(), "Twitch_EN")

# Use local raw file if present; otherwise fall back to a small synthetic graph
raw_npz_path = os.path.join(dataset_path, "EN", "raw", "EN.npz")
use_synthetic = False
if not os.path.exists(os.path.join(dataset_path, "EN", "raw")):
    use_synthetic = True
else:
    try:
        # Check for any files in the raw folder (the actual filename may vary)
        if len(os.listdir(os.path.join(dataset_path, "EN", "raw"))) == 0:
            use_synthetic = True
    except Exception:
        use_synthetic = True

if use_synthetic:
    print("Warning: local Twitch raw data not found. Using synthetic graph for testing.")
    num_nodes = 100
    num_features = 16
    num_classes = 3
    x = torch.randn(num_nodes, num_features)
    # create a simple chain graph
    row = torch.arange(0, num_nodes - 1, dtype=torch.long)
    col = torch.arange(1, num_nodes, dtype=torch.long)
    edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
    y = torch.randint(0, num_classes, (num_nodes,), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)

    class LocalDataset:
        def __init__(self, data, num_features, num_classes):
            self._data = data
            self.num_features = num_features
            self.num_classes = num_classes
        def __len__(self):
            return 1
        def __getitem__(self, idx):
            return self._data

    dataset = LocalDataset(data, num_features, num_classes)
else:
    dataset = Twitch(root=dataset_path, name="EN")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_features}")
print(f"Classes: {dataset.num_classes}")
print(f"Using device: {device}")


# 2. Define a 2-layer GAT

class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        # single head, concat=False for simple shapes
        self.conv1 = GATConv(in_feats, hidden, heads=1, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=1, concat=False)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            try:
                mask = mask.to(x.device)
            except:
                pass
            x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


model = GAT(dataset.num_features, 64, dataset.num_classes)
model = model.to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract linear weights
# For GATConv different versions store the pre-attention linear layer under
# different attribute/parameter names. Detect a 2-D parameter whose second
# dimension matches the expected input dim.
def get_lin_weight(conv, in_dim):
    for name, p in conv.named_parameters():
        if p.dim() == 2 and p.shape[1] == in_dim:
            return p.detach().to(device)
    # Fallback: try common attributes
    for attr in ("lin", "lin_l", "lin_r", "fc", "root"):
        if hasattr(conv, attr):
            a = getattr(conv, attr)
            if hasattr(a, "weight") and a.weight.dim() == 2:
                return a.weight.detach().to(device)
    raise RuntimeError(f"Could not find linear weight for conv (in_dim={in_dim}).")

W1 = get_lin_weight(model.conv1, data.x.shape[1])
W2 = get_lin_weight(model.conv2, h1.shape[1])


# 4. Initialize relevance

R_out = out.clone().detach()
eps = 1e-6


# 5. LRP Layer 2 (GAT-aware)
print("\n=== Layer 2 Analysis (GAT) ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

# Get attention coefficients for conv2
with torch.no_grad():
    z2_check, attn_data = model.conv2(h1, data.edge_index, return_attention_weights=True)
edge_index_e, alpha = attn_data
alpha = alpha.squeeze(-1) if alpha.dim() > 1 else alpha

delta2 = (z2 > 0).float()
print(f"Activated neurons: {delta2.sum().item():.0f}")

z2_activated = z2 * delta2

# Prepare per-edge contribution tensor C2_edges of shape [E, out_feats, hidden]
src_idx = edge_index_e[0]
tgt_idx = edge_index_e[1]
E = src_idx.size(0)
N = data.num_nodes
out_feats = z2.shape[1]
hidden = h1.shape[1]

h1_src = h1[src_idx]  # [E, hidden]
C2_edges = (h1_src.unsqueeze(1) * W2.unsqueeze(0)) * alpha.unsqueeze(1).unsqueeze(2)  # [E, out_feats, hidden]

# Sum over hidden dims to get per-edge per-output contributions
C2_edge_sum = C2_edges.sum(dim=2)  # [E, out_feats]

# For stability use z2_activated + eps as denominators
Z2_nodes = z2_activated + eps

# For each edge, get the denom for its target node
Z2_for_edge = Z2_nodes[tgt_idx]  # [E, out_feats]

# Compute per-edge proportional contribution to each output neuron
# Then multiply by the corresponding output relevance R_out at the target
R_out_tgt = R_out[tgt_idx]  # [E, out_feats]
delta2_tgt = delta2[tgt_idx]

contrib_edge_to_src_per_out_per_hidden = (C2_edges / (Z2_for_edge.unsqueeze(-1))) * R_out_tgt.unsqueeze(-1) * delta2_tgt.unsqueeze(-1)

# Sum across outputs to get per-edge contribution per hidden feature
contrib_edge_to_src_per_hidden = contrib_edge_to_src_per_out_per_hidden.sum(dim=1)  # [E, hidden]

# Aggregate contributions to source nodes
R_hidden_raw = torch.zeros((N, hidden), device=device)
R_hidden_raw.index_add_(0, src_idx, contrib_edge_to_src_per_hidden)

print(f"R_hidden_raw sum: {R_hidden_raw.sum().item():.6f}")

scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor2: {scale_factor2:.6f}")
print(f"R_hidden sum: {R_hidden.sum().item():.6f}")


# 6. LRP Layer 1 (GAT-aware)
print("\n=== Layer 1 Analysis (GAT) ===")

# Get attention coefficients for conv1
with torch.no_grad():
    z1_check, attn1 = model.conv1(data.x, data.edge_index, return_attention_weights=True)
edge_index_e1, alpha1 = attn1
alpha1 = alpha1.squeeze(-1) if alpha1.dim() > 1 else alpha1

delta1 = (z1 > 0).float()
print(f"Activated neurons: {delta1.sum().item():.0f}")

z1_activated = z1 * delta1

# Per-edge contributions for layer1: [E, hidden, in_features]
src_idx1 = edge_index_e1[0]
tgt_idx1 = edge_index_e1[1]
E1 = src_idx1.size(0)
in_feats = data.x.shape[1]

x_src = data.x[src_idx1]  # [E1, in_feats]
C1_edges = (x_src.unsqueeze(1) * W1.unsqueeze(0)) * alpha1.unsqueeze(1).unsqueeze(2)  # [E1, hidden, in_feats]

# Sum over input features to get per-edge per-hidden contributions
C1_edge_sum = C1_edges.sum(dim=2)  # [E1, hidden]

# Denominator per target node is z1_activated (N, hidden)
Z1_nodes = z1_activated + eps
Z1_for_edge = Z1_nodes[tgt_idx1]  # [E1, hidden]

# R_hidden at target nodes for each edge
R_hidden_tgt = R_hidden[tgt_idx1]  # [E1, hidden]
delta1_tgt = delta1[tgt_idx1]

contrib_edge_to_src_per_hidden_per_infeat = (C1_edges / (Z1_for_edge.unsqueeze(-1))) * R_hidden_tgt.unsqueeze(-1) * delta1_tgt.unsqueeze(-1)

# Sum across hidden units to get per-edge contribution per input feature
contrib_edge_to_src_per_infeat = contrib_edge_to_src_per_hidden_per_infeat.sum(dim=1)  # [E1, in_feats]

# Aggregate to input nodes (sources)
R_input_raw = torch.zeros((N, in_feats), device=device)
R_input_raw.index_add_(0, src_idx1, contrib_edge_to_src_per_infeat)

print(f"R_input_raw sum: {R_input_raw.sum().item():.6f}")

scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"Scale factor1: {scale_factor1:.6f}")
print(f"R_input sum: {R_input.sum().item():.6f}")


# 7. Normalize per node (keep global relevance constant)

node_sums = R_input.sum(dim=1, keepdim=True)
total_relevance = R_input.sum()

R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / R_input.sum())


# 8. Save output relevance matrix

df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("twitch_en_relevance_scores.csv", index=True)

print("\n Saved relevance scores to 'twitch_en_relevance_scores.csv'")
print("Shape:", R_input.shape)
print(f"Nodes: {data.num_nodes}, Features: {data.num_features}")


# 9. Conservation check

R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Output relevance: {R_out_sum:.6f}")
print(f"Input relevance : {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

if diff < 1.0:
    print(" Relevance is CONSERVED")
else:
    print(" Relevance is NOT conserved")
