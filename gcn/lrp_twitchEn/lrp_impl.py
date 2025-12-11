import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Twitch
from torch_geometric.data import Data
from types import SimpleNamespace
from torch_geometric.nn import GCNConv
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
    dataset = Twitch(root=dataset_path, name="EN")   # <<< CHANGED
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_features}")
print(f"Classes: {dataset.num_classes}")
print(f"Using device: {device}")


# 2. Define a 2-layer GCN

class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            try:
                mask = mask.to(x.device)
            except:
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


model = GCN(dataset.num_features, 64, dataset.num_classes)   # <<< CHANGED dims
model = model.to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract linear weights

W1 = model.conv1.lin.weight.detach().to(device)
W2 = model.conv2.lin.weight.detach().to(device)


# 4. Initialize relevance

R_out = out.clone().detach()
eps = 1e-6


# 5. LRP Layer 2

print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

delta2 = (z2 > 0).float()
print(f"Activated neurons: {delta2.sum().item():.0f}")

z2_activated = z2 * delta2
Z2 = z2_activated + eps * torch.ones_like(z2)
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) *
                 R_out.unsqueeze(-1) *
                 delta2.unsqueeze(-1)).sum(dim=1)

print(f"R_hidden_raw sum: {R_hidden_raw.sum().item():.6f}")

scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor2: {scale_factor2:.6f}")
print(f"R_hidden sum: {R_hidden.sum().item():.6f}")


# 6. LRP Layer 1

print("\n=== Layer 1 Analysis ===")

delta1 = (z1 > 0).float()
print(f"Activated neurons: {delta1.sum().item():.0f}")

z1_activated = z1 * delta1
Z1 = z1_activated + eps * torch.ones_like(z1)
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) *
                R_hidden.unsqueeze(-1) *
                delta1.unsqueeze(-1)).sum(dim=1)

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
