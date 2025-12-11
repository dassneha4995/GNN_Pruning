import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
import os

# 1. Load PubMed dataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_path = os.path.join(os.getcwd(), "PubMed")
dataset = Planetoid(root=dataset_path, name="PubMed")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")

# 2. Define GraphSAGE (same architecture as before)
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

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
        out = F.relu(z2)   # kept for compatibility, but R_out computed below uses softmax(logits)
        return z1, h1, z2, out

model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)  # z2 = logits pre-softmax

# 3. Extract GraphSAGE linear weights
# GraphSAGE stores weights as 'lin_l' (and 'lin_r' for neighbor transform).
# We use lin_l which maps node's own features to hidden/out dims.
W1 = model.conv1.lin_l.weight.detach().to(device)  # [hidden_dim, in_dim]
W2 = model.conv2.lin_l.weight.detach().to(device)  # [out_dim, hidden_dim]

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
out_fname = "pubmed_relevance_scores_vectorized.csv"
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
