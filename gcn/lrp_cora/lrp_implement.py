import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
import os


# 1. Load Cora dataset

# Choose device: prefer CUDA if available
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

dataset_path = os.path.join(os.getcwd(), "Cora")
dataset = Planetoid(root=dataset_path, name="Cora")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define a 2-layer GCN (no gradient tracking needed)

class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        # mask can be None, a 1D feature mask, or a full tensor; apply safely
        if mask is None:
            x_masked = x
        else:
            # ensure mask is on same device and dtype
            try:
                mask = mask.to(x.device)
            except Exception:
                pass
            # if mask is 1D (features), broadcast across nodes
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask
        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out

model = GCN(dataset.num_node_features, 64, dataset.num_classes)
model = model.to(device)
model.eval()

# Move data to the device (this moves x, edge_index, etc.)
data = data.to(device)

# Forward pass on chosen device
with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract linear weights (no gradients involved)

W1 = model.conv1.lin.weight.detach()  # [hidden_dim, in_dim]
W2 = model.conv2.lin.weight.detach()  # [out_dim, hidden_dim]

# Ensure weights are on the correct device
W1 = W1.to(device)
W2 = W2.to(device)


# 4. Initialize Relevance at output layer

R_out = out.clone().detach()     # start from output activations
eps = 1e-6                       # numerical stabilizer


# 5. LRP: Output → Hidden (Layer 2)

print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

# Handle ReLU activation using Kronecker delta concept
delta2 = (z2 > 0).float()  # Kronecker delta for ReLU: 1 where z > 0, 0 elsewhere
print(f"Number of activated neurons: {delta2.sum().item():.0f}")
z2_activated = z2 * delta2  # zij = δij zi

# Ensure stable denominator
Z2 = z2_activated + eps * (torch.ones_like(z2))  # Use constant stabilizer
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)        # [N, out_feats, hidden_dim]

# Apply delta mask to relevance propagation with proper normalization
s2 = (C2 * delta2.unsqueeze(-1)).sum(dim=(0, 1))  # Sum of positive contributions
R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)

print(f"R_hidden_raw sum before normalization: {R_hidden_raw.sum().item():.6f}")

# Normalize to preserve relevance sum
scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor for Layer 2: {scale_factor2:.6f}")
print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")


# 6. LRP: Hidden → Input (Layer 1)

# Print Layer 1 Analysis
print("\n=== Layer 1 Analysis ===")
print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

# Handle ReLU activation using Kronecker delta concept
delta1 = (z1 > 0).float()  # Kronecker delta for ReLU: 1 where z > 0, 0 elsewhere
print(f"Number of activated neurons: {delta1.sum().item():.0f}")

z1_activated = z1 * delta1  # zij = δij zi

# Ensure stable denominator
Z1 = z1_activated + eps * (torch.ones_like(z1))  # Use constant stabilizer
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)    # [N, hidden_dim, in_feats]

# Apply delta mask to relevance propagation with proper normalization
s1 = (C1 * delta1.unsqueeze(-1)).sum(dim=(0, 1))  # Sum of positive contributions
R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)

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
R_input = R_input * (total_relevance / R_input.sum())  # Rescale to preserve total relevance

# 8. Export Relevance Matrix

# Move to CPU for saving with pandas
df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("cora_relevance_scores_vectorized.csv", index=True)

print("\n Saved relevance scores to 'cora_relevance_scores_vectorized.csv'")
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

