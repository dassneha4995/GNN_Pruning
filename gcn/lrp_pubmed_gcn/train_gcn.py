"""
Train GCN on PubMed dataset for node classification.
- 2-layer GCN
- Save checkpoint
- Save original accuracy metrics (Acc, F1, Prec, Recall, ROC)
- Compute and save relevance scores using LRP
"""

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import os
import json


# ==================== Configuration ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 64
N_LAYERS = 2
EPOCHS = 200
LR = 0.01
WEIGHT_DECAY = 5e-4
CHECKPOINT_PATH = "gcn_pubmed_checkpoint.pt"
METRICS_PATH = "original_metrics.json"
RELEVANCE_PATH = "pubmed_relevance_scores.csv"


# ==================== Load Dataset ====================
print("Loading PubMed dataset...")
dataset_path = os.path.join(os.getcwd(), "PubMed")
dataset = Planetoid(root=dataset_path, name="PubMed")
data = dataset[0].to(DEVICE)

print(f"Dataset: {dataset}")
print(f"Nodes: {data.num_nodes}, Features: {data.num_node_features}, Classes: {dataset.num_classes}")
print(f"Train/Val/Test: {data.train_mask.sum().item()}/{data.val_mask.sum().item()}/{data.test_mask.sum().item()}")
print(f"Device: {DEVICE}")


# ==================== Define GCN Model ====================
class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, n_layers=2):
        super().__init__()
        self.n_layers = n_layers
        self.convs = torch.nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(in_feats, hidden))
        
        # Hidden layers (if n_layers > 2)
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        
        # Output layer
        self.convs.append(GCNConv(hidden, out_feats))

    def forward(self, x, edge_index, mask=None):
        """Forward pass with optional feature mask"""
        if mask is not None:
            mask = mask.to(x.device)
            x = x * mask
        
        activations = [x]  # Store activations for LRP
        pre_activations = []  # Store pre-activation values
        
        for i, conv in enumerate(self.convs[:-1]):
            z = conv(x, edge_index)
            pre_activations.append(z)
            x = F.relu(z)
            activations.append(x)
        
        # Final layer (no ReLU for logits)
        z = self.convs[-1](x, edge_index)
        pre_activations.append(z)
        activations.append(z)
        
        return z, activations, pre_activations


# ==================== Training Functions ====================
def train(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out, _, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


def evaluate(model, data, mask):
    model.eval()
    with torch.no_grad():
        out, _, _ = model(data.x, data.edge_index)
        pred = out[mask].argmax(dim=1).cpu().numpy()
        true = data.y[mask].cpu().numpy()
        probs = F.softmax(out[mask], dim=1).cpu().numpy()
    return pred, true, probs


def compute_metrics(pred, true, probs, num_classes):
    """Compute accuracy, F1, precision, recall, and ROC-AUC"""
    acc = accuracy_score(true, pred)
    f1 = f1_score(true, pred, average='macro')
    precision = precision_score(true, pred, average='macro')
    recall = recall_score(true, pred, average='macro')
    
    # ROC-AUC for multiclass
    try:
        # One-vs-Rest ROC-AUC
        roc_auc = roc_auc_score(true, probs, multi_class='ovr', average='macro')
    except ValueError:
        roc_auc = None
    
    return {
        'accuracy': acc,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc
    }


# ==================== LRP Functions ====================
def compute_lrp_relevance(model, data, eps=1e-6):
    """
    Compute Layer-wise Relevance Propagation for the GCN model.
    Returns relevance scores for input features.
    """
    model.eval()
    with torch.no_grad():
        out, activations, pre_activations = model(data.x, data.edge_index)
    
    # Initialize relevance at output (use softmax output as initial relevance)
    R = out.clone().detach()
    
    print(f"\n=== LRP Computation ===")
    print(f"Initial relevance sum: {R.sum().item():.6f}")
    
    # Backpropagate relevance through layers (reverse order)
    for i in range(len(model.convs) - 1, -1, -1):
        layer = model.convs[i]
        
        # Get weight matrix
        W = layer.lin.weight.detach()
        
        # Get input activation to this layer
        h_in = activations[i]
        
        # Get pre-activation value
        z = pre_activations[i]
        
        # Apply ReLU indicator (except for last layer)
        if i < len(model.convs) - 1:
            delta = (z > 0).float()
            z_activated = z * delta
        else:
            delta = torch.ones_like(z)
            z_activated = z
        
        # LRP-epsilon rule
        Z = z_activated + eps * torch.sign(z_activated + 1e-9)
        C = h_in.unsqueeze(1) * W.unsqueeze(0)  # [N, out_dim, in_dim]
        
        R_new = ((C / Z.unsqueeze(-1)) * R.unsqueeze(-1) * delta.unsqueeze(-1)).sum(dim=1)
        
        # Scale to conserve relevance
        scale = R.sum() / (R_new.sum() + eps)
        R = R_new * scale
        
        print(f"Layer {i}: Relevance sum = {R.sum().item():.6f}")
    
    # Normalize per node
    node_sums = R.sum(dim=1, keepdim=True)
    total_relevance = R.sum()
    R = R / (node_sums + eps)
    R = R * (total_relevance / (R.sum() + eps))
    
    print(f"Final input relevance sum: {R.sum().item():.6f}")
    
    return R


# ==================== Main Training Loop ====================
print("\n" + "="*50)
print("Training GCN Model")
print("="*50)

model = GCN(dataset.num_node_features, HIDDEN_DIM, dataset.num_classes, n_layers=N_LAYERS)
model = model.to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

best_val_acc = 0
best_model_state = None

for epoch in range(1, EPOCHS + 1):
    loss = train(model, data, optimizer)
    
    # Validation
    pred, true, probs = evaluate(model, data, data.val_mask)
    val_acc = accuracy_score(true, pred)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = model.state_dict().copy()
    
    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")

# Load best model
model.load_state_dict(best_model_state)
print(f"\nBest validation accuracy: {best_val_acc:.4f}")


# ==================== Save Checkpoint ====================
print("\n" + "="*50)
print("Saving Checkpoint")
print("="*50)

checkpoint = {
    'model_state_dict': model.state_dict(),
    'model_config': {
        'in_feats': dataset.num_node_features,
        'hidden': HIDDEN_DIM,
        'out_feats': dataset.num_classes,
        'n_layers': N_LAYERS
    },
    'best_val_acc': best_val_acc
}
torch.save(checkpoint, CHECKPOINT_PATH)
print(f"Checkpoint saved to: {CHECKPOINT_PATH}")


# ==================== Compute and Save Metrics ====================
print("\n" + "="*50)
print("Computing Metrics on Test Set")
print("="*50)

pred, true, probs = evaluate(model, data, data.test_mask)
metrics = compute_metrics(pred, true, probs, dataset.num_classes)

print(f"Accuracy:  {metrics['accuracy']:.4f}")
print(f"F1 Score:  {metrics['f1_score']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall:    {metrics['recall']:.4f}")
print(f"ROC-AUC:   {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "ROC-AUC: N/A")

# Save metrics
with open(METRICS_PATH, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"\nMetrics saved to: {METRICS_PATH}")


# ==================== Compute and Save Relevance Scores ====================
print("\n" + "="*50)
print("Computing LRP Relevance Scores")
print("="*50)

R_input = compute_lrp_relevance(model, data)

# Save to CSV
df = pd.DataFrame(R_input.cpu().numpy())
df.to_csv(RELEVANCE_PATH, index=True)
print(f"\nRelevance scores saved to: {RELEVANCE_PATH}")
print(f"Shape: {R_input.shape} (Nodes: {data.num_nodes}, Features: {data.num_node_features})")


# ==================== Conservation Check ====================
print("\n=== LRP Conservation Check ===")
model.eval()
with torch.no_grad():
    out, _, _ = model(data.x, data.edge_index)

R_out_sum = out.sum().item()
R_in_sum = R_input.sum().item()

print(f"Output relevance sum: {R_out_sum:.6f}")
print(f"Input relevance sum:  {R_in_sum:.6f}")
print(f"Difference: {abs(R_out_sum - R_in_sum):.6f}")

print("\n" + "="*50)
print("Training Complete!")
print("="*50)
print(f"Outputs:")
print(f"  - Checkpoint: {CHECKPOINT_PATH}")
print(f"  - Metrics: {METRICS_PATH}")
print(f"  - Relevance scores: {RELEVANCE_PATH}")
