import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GATConv


# 1. Load Amazon-Photo dataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_path = os.path.join(os.getcwd(), "Amazon_Photo")
dataset = Amazon(root=dataset_path, name="Photo")
data = dataset[0]

print(f"Dataset loaded: {dataset}")
print(f"Nodes: {data.num_nodes}, Features per node: {data.num_node_features}")
print(f"Using device: {device}")


# 2. Define a 2-layer GAT

class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=8, out_heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=True)
        self.conv2 = GATConv(hidden * heads, out_feats, heads=out_heads, concat=False)
        self.heads = heads
        self.out_heads = out_heads

    def forward(self, x, edge_index, mask=None, return_attention_weights=False):
        if mask is None:
            x_masked = x
        else:
            try:
                mask = mask.to(x.device)
            except Exception:
                pass
            x_masked = x * mask

        # Layer 1
        if return_attention_weights:
            z1, (edge_index1, alpha1) = self.conv1(x_masked, edge_index, return_attention_weights=True)
        else:
            z1 = self.conv1(x_masked, edge_index)
            alpha1 = None
        h1 = F.elu(z1)
        
        # Layer 2
        if return_attention_weights:
            z2, (edge_index2, alpha2) = self.conv2(h1, edge_index, return_attention_weights=True)
        else:
            z2 = self.conv2(h1, edge_index)
            alpha2 = None
        out = F.elu(z2)
        
        if return_attention_weights:
            return z1, h1, z2, out, alpha1, alpha2, edge_index1
        return z1, h1, z2, out


model = GAT(dataset.num_node_features, 8, dataset.num_classes, heads=8, out_heads=1)
model = model.to(device)
model.eval()

data = data.to(device)

with torch.no_grad():
    z1, h1, z2, out, alpha1, alpha2, edge_index_att = model(data.x, data.edge_index, return_attention_weights=True)


# 3. Extract linear weights for GATConv
def _get_gat_linear_weight(conv):
    """
    Extract linear transformation weights from GATConv layer.
    GATConv typically has 'lin_src' or 'lin_l' for source node transformation.
    """
    if hasattr(conv, 'lin_src'):
        W = conv.lin_src.weight.detach()
    elif hasattr(conv, 'lin_l'):
        W = conv.lin_l.weight.detach()
    elif hasattr(conv, 'lin'):
        W = conv.lin.weight.detach()
    else:
        # Fallback: find the first linear weight
        weights = []
        for name, p in conv.named_parameters():
            if 'weight' in name and p.dim() == 2 and 'att' not in name:
                weights.append(p.detach())
        if len(weights) == 0:
            raise RuntimeError('Cannot find linear weights for GATConv')
        W = weights[0]
    return W.to(device)


W1 = _get_gat_linear_weight(model.conv1)  # Shape: [hidden * heads, in_feats]
W2 = _get_gat_linear_weight(model.conv2)  # Shape: [out_feats * out_heads, hidden * heads]


# 4. Initialize relevance

R_out = out.clone().detach()
eps = 1e-6


# 5. LRP Layer 2 (from output neurons to hidden neurons)

print("\n=== Layer 2 Analysis ===")
print(f"Initial R_out sum: {R_out.sum().item():.6f}")

delta2 = (z2 > 0).float()
print(f"Number of activated neurons: {delta2.sum().item():.0f}")

z2_activated = z2 * delta2
Z2 = z2_activated + eps * torch.ones_like(z2)

# W2 expected shape: [out_feats, hidden * heads]
C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
print(f"R_hidden_raw sum: {R_hidden_raw.sum().item():.6f}")

scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
R_hidden = R_hidden_raw * scale_factor2

print(f"Scale factor2: {scale_factor2:.6f}")
print(f"R_hidden sum: {R_hidden.sum().item():.6f}")


# 6. LRP Layer 1 (from hidden neurons to input features)

print("\n=== Layer 1 Analysis ===")

delta1 = (z1 > 0).float()
print(f"Activated neurons: {delta1.sum().item():.0f}")

z1_activated = z1 * delta1
Z1 = z1_activated + eps * torch.ones_like(z1)

# W1 expected shape: [hidden * heads, in_feats]
C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
print(f"R_input_raw sum: {R_input_raw.sum().item():.6f}")

scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
R_input = R_input_raw * scale_factor1

print(f"Scale factor1: {scale_factor1:.6f}")
print(f"R_input sum: {R_input.sum().item():.6f}")


# 7. Normalize per node (preserve total relevance)

node_sums = R_input.sum(dim=1, keepdim=True)
total_relevance = R_input.sum()
R_input = R_input / (node_sums + eps)
R_input = R_input * (total_relevance / (R_input.sum() + eps))


# 8. Save results

df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv("amazon_photo_relevance_scores.csv", index=True)

print("\nSaved relevance scores to 'amazon_photo_relevance_scores.csv'")
print("Shape:", R_input.shape)
print(f"Nodes = {data.num_nodes}, Features = {data.num_node_features}")


# 9. Conservation check

R_out_sum = R_out.sum().item()
R_in_sum = R_input.sum().item()
diff = abs(R_out_sum - R_in_sum)

print("\n=== LRP Conservation Check ===")
print(f"Output relevance: {R_out_sum:.6f}")
print(f"Input relevance : {R_in_sum:.6f}")
print(f"Difference: {diff:.6f}")

if diff < 1.0:
    print("✓ Relevance CONSERVED (difference < 1)")
else:
    print("✗ Relevance NOT conserved")


# 10. Optional: Attention weights analysis
print("\n=== Attention Weights Info ===")
print(f"Layer 1 attention shape: {alpha1.shape}")
print(f"Layer 2 attention shape: {alpha2.shape}")
print(f"Mean attention Layer 1: {alpha1.mean().item():.6f}")
print(f"Mean attention Layer 2: {alpha2.mean().item():.6f}")
