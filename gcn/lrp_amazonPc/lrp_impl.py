import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv
import os


# 1. Load Amazon Computers dataset

device = torch.device("cpu")

dataset_path = os.path.join(os.getcwd(), "AmazonComputers")
dataset = Amazon(root=dataset_path, name="Computers")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define 2-layer GCN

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
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out

model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract Weights

W1 = model.conv1.lin.weight.detach().to(device)
W2 = model.conv2.lin.weight.detach().to(device)


# 4. Initialize Relevance

R_out = out.clone().detach()
eps = 1e-6


# 5. LRP: Layer 2 (hidden ← output)

print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

delta2 = (z2 > 0).float()
z2_activated = z2 * delta2

Z2 = z2_activated + eps * torch.ones_like(z2)
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)

scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"R_hidden sum after normalization: {R_hidden.sum().item():.6f}")


# 6. LRP: Layer 1 (input ← hidden)

print("\n=== Layer 1 Analysis ===")
delta1 = (z1 > 0).float()
z1_activated = z1 * delta1

Z1 = z1_activated + eps * torch.ones_like(z1)
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)

scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"R_input sum after normalization: {R_input.sum().item():.6f}")


# 7. Per-node normalization

node_sums = R_input.sum(dim=1, keepdim=True)
total_relevance = R_input.sum()

R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / R_input.sum())


# 8. Save CSV

df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("amazon_computers_relevance_scores.csv", index=True)

print("\n Saved relevance scores to 'amazon_computers_relevance_scores.csv'")
print("Shape:", R_input.shape)


# 9. Conservation Check

R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Output Layer Relevance: {R_out_sum:.6f}")
print(f"Input Layer  Relevance: {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

print("Relevance CONSERVED" if diff < 1 else "Relevance NOT conserved")
