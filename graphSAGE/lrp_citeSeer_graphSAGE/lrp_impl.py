import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
import os


# 1. Load Citeseer dataset

# ---- Added line for CPU/CUDA auto-selection ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -------------------------------------------------

dataset_path = os.path.join(os.getcwd(), "Citeseer")
dataset = Planetoid(root=dataset_path, name="CiteSeer")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define GraphSAGE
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
        out = F.relu(z2)
        return z1, h1, z2, out


model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract GraphSAGE linear weights
W1 = model.conv1.lin_l.weight.detach().to(device)
W2 = model.conv2.lin_l.weight.detach().to(device)


# 4. Initialize relevance
R_out = out.clone().detach()
eps = 1e-6


# 5. LRP: Output → Hidden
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

print(f"Scale factor for Layer 2: {scale_factor2:.6f}")
print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")


# 6. LRP: Hidden → Input
print("\n=== Layer 1 Analysis ===")
print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

delta1 = (z1 > 0).float()
print(f"Number of activated neurons: {delta1.sum().item():.0f}")

z1_activated = z1 * delta1
Z1 = z1_activated + eps * torch.ones_like(z1)
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) *
               R_hidden.unsqueeze(-1) *
               delta1.unsqueeze(-1)).sum(dim=1)

print(f"R_input_raw sum before normalization: {R_input_raw.sum().item():.6f}")

scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"Scale factor for Layer 1: {scale_factor1:.6f}")
print(f"R_input sum after normalization: {R_input.sum().item():.6f}")


# 7. Normalize per node
node_sums = R_input.sum(dim=1, keepdim=True)
total_relevance = R_input.sum()

R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / R_input.sum())


# 8. Save CSV
df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("citeseer_relevance_scores_vectorized.csv", index=True)

print("\n Saved relevance scores to 'citeseer_relevance_scores_vectorized.csv'")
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

if diff < 1.0:
    print(" Relevance is CONSERVED (difference < 1)")
else:
    print(" Relevance is NOT conserved (difference >= 1)")
