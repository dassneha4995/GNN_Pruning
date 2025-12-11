import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
import os

# Choose device: prefer CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Cora
dataset_path = os.path.join(os.getcwd(), "Cora")
dataset = Planetoid(root=dataset_path, name="Cora")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        # Use heads=1 and concat=False to keep shapes simple
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

    def forward(self, x, edge_index):
        # Return pre-activation (z1, z2), post-activation (h1, out), and attentions
        z1, (e1, attn1) = self.conv1(x, edge_index, return_attention_weights=True)
        h1 = F.relu(z1)
        z2, (e2, attn2) = self.conv2(h1, edge_index, return_attention_weights=True)
        out = F.relu(z2)
        return z1, h1, z2, out, (e1, attn1), (e2, attn2)


model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads=1)
model = model.to(device)
model.eval()

# Move data to device
data = data.to(device)

# Forward passes to get attentions
with torch.no_grad():
    z1, h1, z2, out, (e1, attn1), (e2, attn2) = model(data.x, data.edge_index)

# Helper to robustly extract linear weight matrix from a conv layer
def extract_lin_weight(conv):
    # Try common attribute names
    candidates = [
        getattr(conv, 'lin', None),
        getattr(conv, 'lin_l', None),
        getattr(conv, 'lin_src', None),
        getattr(conv, 'lin_r', None),
    ]
    for c in candidates:
        if isinstance(c, torch.nn.Linear):
            return c.weight.detach()
        if isinstance(c, torch.Tensor):
            return c.detach()
    # fallback: search state_dict for a 2D weight
    for k, v in conv.state_dict().items():
        if v.dim() == 2:
            return v.detach()
    raise RuntimeError('Could not find linear weight in conv')

# 3. Extract linear weights (no gradients involved)
W1 = extract_lin_weight(model.conv1)  # [hidden_dim, in_dim]
W2 = extract_lin_weight(model.conv2)  # [out_dim, hidden_dim]

W1 = W1.to(device)
W2 = W2.to(device)

# 4. Initialize Relevance at output layer
R_out = out.clone().detach()     # start from output activations
eps = 1e-6                       # numerical stabilizer

# Convert attention tensors to 1D per-edge vectors
# attn returned shape might be [E, heads] or [E]; squeeze last dim
attn1 = attn1.squeeze(-1) if attn1 is not None else None
attn2 = attn2.squeeze(-1) if attn2 is not None else None

# Edge indices returned by convs (should match data.edge_index ordering)
e2_idx = e2
if e2_idx is None:
    e2_idx = data.edge_index

e1_idx = e1
if e1_idx is None:
    e1_idx = data.edge_index

# 5. LRP: Output -> Hidden (Layer 2)
print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

# Kronecker delta for ReLU
delta2 = (z2 > 0).float()
print(f"Number of activated neurons: {delta2.sum().item():.0f}")
z2_activated = z2 * delta2  # [N, out_dim]

# Prepare per-edge contributions for conv2
src2 = e2_idx[0].to(torch.long)
tgt2 = e2_idx[1].to(torch.long)
E = src2.size(0)
N = data.num_nodes
out_dim = z2.shape[1]
hidden_dim = h1.shape[1]

# H1 transformed by W2: H1_trans = h1 @ W2.T -> shape [N, out_dim]
H1_trans = torch.matmul(h1, W2.t())

# per-edge transformed source features
H1_src = H1_trans[src2]  # [E, out_dim]

# attention per edge
alpha2 = attn2.to(device) if attn2 is not None else torch.ones(E, device=device)
alpha2 = alpha2.view(-1, 1)  # [E, 1]

# per-edge per-output contribution: alpha * H1_src -> [E, out_dim]
C2_edge = alpha2 * H1_src

# For numerical stability, build Z2 per target by summing incoming contributions
Z2_per_edge = z2_activated[tgt2] + eps  # [E, out_dim]

# R_out per target
R_out_tgt = R_out[tgt2]  # [E, out_dim]

# contribution to hidden (via W2 weights) needs to be split to hidden units.
# Build per-edge per-out per-hidden contributions: alpha * (h1_src.unsqueeze(1) * W2.unsqueeze(0))
# h1_src: [E, hidden_dim], W2: [out_dim, hidden_dim]
h1_src = h1[src2]  # [E, hidden_dim]
# Expand and multiply -> [E, out_dim, hidden_dim]
C2_full = (h1_src.unsqueeze(1) * W2.unsqueeze(0)) * alpha2.unsqueeze(-1)

# Now compute per-edge contribution assigned to hidden units using LRP rule
# ((C2_full / Z2_per_edge.unsqueeze(-1)) * R_out_tgt.unsqueeze(-1)).sum(dim=1) -> [E, hidden_dim]
contribs_edge_hidden = ((C2_full / Z2_per_edge.unsqueeze(-1)) * R_out_tgt.unsqueeze(-1)).sum(dim=1)

# Accumulate per source node
R_hidden_raw = torch.zeros((N, hidden_dim), device=device)
R_hidden_raw.index_add_(0, src2, contribs_edge_hidden)

print(f"R_hidden_raw sum before normalization: {R_hidden_raw.sum().item():.6f}")

# Normalize to preserve relevance sum
scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor for Layer 2: {scale_factor2:.6f}")
print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")

# 6. LRP: Hidden -> Input (Layer 1)
print("\n=== Layer 1 Analysis ===")
print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

delta1 = (z1 > 0).float()
print(f"Number of activated neurons: {delta1.sum().item():.0f}")
z1_activated = z1 * delta1  # [N, hidden_dim]

# Layer1 edge info
src1 = e1_idx[0].to(torch.long)
tgt1 = e1_idx[1].to(torch.long)
E1 = src1.size(0)

# X transformed by W1: X_src @ W1.T would produce [N, hidden_dim]
X_trans = torch.matmul(data.x, W1.t())
X_src = X_trans[src1]  # [E1, hidden_dim]

alpha1 = attn1.to(device) if attn1 is not None else torch.ones(E1, device=device)
alpha1 = alpha1.view(-1, 1)

# Per-edge per-hidden-per-input contributions: alpha * (x_src.unsqueeze(1) * W1.unsqueeze(0))
x_src_features = data.x[src1]  # [E1, in_dim]
in_dim = data.x.shape[1]

C1_full = (x_src_features.unsqueeze(1) * W1.unsqueeze(0)) * alpha1.unsqueeze(-1)  # [E1, hidden_dim, in_dim]

Z1_per_edge = z1_activated[tgt1] + eps  # [E1, hidden_dim]
R_hidden_tgt = R_hidden[tgt1]  # [E1, hidden_dim]

# Compute per-edge contribution to input dims: ((C1_full / Z1) * R_hidden_tgt.unsqueeze(-1)).sum(dim=1) -> [E1, in_dim]
contribs_edge_input = ((C1_full / Z1_per_edge.unsqueeze(-1)) * R_hidden_tgt.unsqueeze(-1)).sum(dim=1)

# Accumulate per source node (input node)
R_input_raw = torch.zeros((N, in_dim), device=device)
R_input_raw.index_add_(0, src1, contribs_edge_input)

print(f"R_input_raw sum before normalization: {R_input_raw.sum().item():.6f}")

# Normalize to preserve relevance sum
scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"Scale factor for Layer 1: {scale_factor1:.6f}")
print(f"R_input sum after normalization: {R_input.sum().item():.6f}")

# 7. Normalize per node while preserving total relevance
node_sums = R_input.sum(dim=1, keepdim=True)  # Get sum per node
total_relevance = R_input.sum()  # Store total relevance
R_input = R_input / (node_sums + eps)  # Normalize per node
R_input = R_input * (total_relevance / (R_input.sum() + eps))  # Rescale to preserve total relevance

# 8. Export Relevance Matrix

# Move to CPU for saving with pandas
df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("cora_relevance_scores_gat.csv", index=True)

print("\n Saved relevance scores to 'cora_relevance_scores_gat.csv'")
print("Shape:", R_input.shape)
print("Rows = nodes (0–2707), Columns = features (0–1432)")

# 9. Conservation Check (Threshold = 1)
R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Total relevance before redistribution (Output Layer): {R_out_sum:.6f}")
print(f"Total relevance after redistribution  (Input Layer) : {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

if diff < 1.0:
    print(" Relevance is CONSERVED (difference < 1)")
else:
    print(" Relevance is NOT conserved (difference >= 1)")
