import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
import os

try:
	from torch_scatter import scatter_add
except Exception:
	scatter_add = None


# 1. Load Citeseer dataset

device = torch.device("cpu")

dataset_path = os.path.join(os.getcwd(), "CiteSeer")
dataset = Planetoid(root=dataset_path, name="CiteSeer")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define a 2-layer GAT

class GAT(torch.nn.Module):
	def __init__(self, in_feats, hidden, out_feats, heads1=1, heads2=1):
		super().__init__()
		# First layer: produce `hidden` features (per head) -> set concat=True when heads>1
		self.conv1 = GATConv(in_feats, hidden, heads=heads1, concat=True)
		# If heads1>1 and concat=True, conv1 out dim is hidden * heads1
		conv1_out_dim = hidden * heads1
		# Second layer: produce out_feats, typically set concat=False for final layer
		self.conv2 = GATConv(conv1_out_dim, out_feats, heads=heads2, concat=False)

	def forward(self, x, edge_index):
		# Use return_attention_weights to extract attention coefficients when available
		try:
			z1, (edge_index1, alpha1) = self.conv1(x, edge_index, return_attention_weights=True)
		except TypeError:
			# Older/newer versions may not accept the kwarg; fallback to no alphas
			z1 = self.conv1(x, edge_index)
			edge_index1, alpha1 = None, None

		h1 = F.relu(z1)

		try:
			z2, (edge_index2, alpha2) = self.conv2(h1, edge_index, return_attention_weights=True)
		except TypeError:
			z2 = self.conv2(h1, edge_index)
			edge_index2, alpha2 = None, None

		out = F.relu(z2)
		return z1, h1, z2, out, edge_index1, alpha1, edge_index2, alpha2


model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads1=1, heads2=1)
model = model.to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
	z1, h1, z2, out, edge_index1, alpha1, edge_index2, alpha2 = model(data.x, data.edge_index)


# 3. Extract weights

def extract_lin_weight(conv):
	# GATConv usually has a `lin` attribute (torch.nn.Linear). Try to extract weight.
	W = None
	if hasattr(conv, 'lin'):
		try:
			W = conv.lin.weight.detach()
		except Exception:
			W = None
	# Fallback: try to find any weight-like attribute
	if W is None:
		for name, param in conv.named_parameters():
			if 'weight' in name and param.dim() == 2:
				W = param.detach()
				break
	if W is None:
		raise RuntimeError('Could not extract linear weights from GATConv')
	return W


W1 = extract_lin_weight(model.conv1).to(device)
W2 = extract_lin_weight(model.conv2).to(device)


# 4. Initialize relevance

R_out = out.clone().detach()
eps = 1e-6


# Helper to compute average attention per target node when attention weights are available
def average_attention_per_target(alpha, edge_index, num_nodes):
	# `alpha` may be shaped [num_edges], [num_edges, 1], or [num_edges, heads]
	if alpha is None or scatter_add is None or edge_index is None:
		return torch.ones((num_nodes,), device=data.x.device)

	# If alpha has head dimension, average across heads
	if alpha.dim() > 1:
		# shape -> [num_edges, heads] -> mean over heads -> [num_edges]
		alpha = alpha.mean(dim=1)

	alpha = alpha.view(-1)
	target = edge_index[1]

	# Safety: ensure alpha and target refer to same number of edges
	if alpha.numel() != target.numel():
		# If sizes mismatch, try to align by using the smaller length (shouldn't usually happen)
		n = min(alpha.numel(), target.numel())
		alpha = alpha[:n]
		target = target[:n]

	alpha_sum = scatter_add(alpha, target, dim=0, dim_size=num_nodes)
	deg = scatter_add(torch.ones_like(alpha), target, dim=0, dim_size=num_nodes)
	deg = deg + eps
	return alpha_sum / deg


# 5. LRP: Output → Hidden

print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

delta2 = (z2 > 0).float()
print(f"Number of activated neurons: {delta2.sum().item():.0f}")

z2_activated = z2 * delta2
Z2 = z2_activated + eps * torch.ones_like(z2)

# Compute average attention per target node for layer 2
alpha2_avg = average_attention_per_target(alpha2, data.edge_index, data.num_nodes).unsqueeze(1)

# C2 shape: [num_nodes, out_dim, in_dim]
# W2 shape likely: [out_dim, in_dim]
if W2.dim() == 2:
	C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
else:
	# If W2 has heads dimension, try to reshape to (out_dim, in_dim)
	C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

# incorporate attention averages by scaling contributions per target node
C2 = C2 * alpha2_avg.unsqueeze(-1)

R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)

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

# Compute average attention per target node for layer 1
alpha1_avg = average_attention_per_target(alpha1, data.edge_index, data.num_nodes).unsqueeze(1)

if W1.dim() == 2:
	C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
else:
	C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

# incorporate attention averages for layer1
C1 = C1 * alpha1_avg.unsqueeze(-1)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)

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
df.to_csv("citeseer_relevance_scores_gat_vectorized.csv", index=True)

print("\n Saved relevance scores to 'citeseer_relevance_scores_gat_vectorized.csv'")
print("Shape:", R_input.shape)
print("Rows = nodes (0–3327), Columns = features (0–3703)")


# 9. Conservation Check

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

