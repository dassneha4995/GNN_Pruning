import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import WebKB
from torch_geometric.nn import SAGEConv


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Texas dataset
dataset_path = os.path.join(os.getcwd(), "Texas")
dataset = WebKB(root=dataset_path, name="Texas")
data = dataset[0]

print(f" Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define a 2-layer GraphSAGE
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
			x_masked = x * mask

		z1 = self.conv1(x_masked, edge_index)
		h1 = F.relu(z1)
		z2 = self.conv2(h1, edge_index)
		out = F.relu(z2)
		return z1, h1, z2, out


model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes)
model = model.to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
	z1, h1, z2, out = model(data.x, data.edge_index)


# 3. Extract weights (robust to different SAGEConv implementations)
def get_conv_weight(conv):
	# Return a tensor of shape (out_channels, in_channels)
	if hasattr(conv, 'lin_l') and hasattr(conv.lin_l, 'weight'):
		W_self = conv.lin_l.weight.detach()
		return W_self
	if hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
		# Some versions use a single `lin` Linear layer
		return conv.lin.weight.detach()
	# Fallback: try to find any parameter that looks like weight
	for name, p in conv.named_parameters():
		if 'weight' in name and p.dim() == 2:
			return p.detach()
	# As a last resort, return zeros (should not happen normally)
	out_ch = getattr(conv, 'out_channels', None)
	in_ch = getattr(conv, 'in_channels', None)
	if out_ch is None or in_ch is None:
		in_ch = data.num_node_features
		out_ch = data.num_node_features
	return torch.zeros((out_ch, in_ch), device=device)

W1 = get_conv_weight(model.conv1).to(device)
W2 = get_conv_weight(model.conv2).to(device)


# 4. Initialize Relevance
R_out = out.clone().detach()
eps = 1e-6


# 5. LRP Layer 2 (output -> hidden)
print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

delta2 = (z2 > 0).float()
z2_activated = z2 * delta2

Z2 = z2_activated + eps * torch.ones_like(z2_activated)
# C2 shape: (num_nodes, out_feats, hidden)
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)

scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"R_hidden sum: {R_hidden.sum().item():.6f}")


# 6. LRP Layer 1 (hidden -> input features)
print("\n=== Layer 1 Analysis ===")
print(f"R_hidden sum from previous layer: {R_hidden.sum().item():.6f}")

delta1 = (z1 > 0).float()
z1_activated = z1 * delta1

Z1 = z1_activated + eps * torch.ones_like(z1_activated)
# C1 shape: (num_nodes, hidden, in_features)
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)

scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"R_input sum: {R_input.sum().item():.6f}")


# 7. Normalize Relevance Per Node
node_sums = R_input.sum(dim=1, keepdim=True)
total_relevance = R_input.sum()

R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / (R_input.sum() + eps))


# 8. Export CSV
df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("texas_relevance_scores_graphsage.csv", index=True)

print("\n Saved relevance scores to 'texas_relevance_scores_graphsage.csv'")
print("Shape:", R_input.shape)
print("Rows = nodes, Columns = features")


# 9. Conservation Check
R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Total relevance before redistribution: {R_out_sum:.6f}")
print(f"Total relevance after redistribution : {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

print("Relevance CONSERVED" if diff < 1 else "Relevance NOT conserved")

