import os
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import pandas as pd
import numpy as np
from utils_lrp import compute_lrp_gcn

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Load dataset
dataset = Planetoid(root=os.path.join(os.getcwd(), 'Cora'), name='Cora')
data = dataset[0].to(device)

class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # logits
        return z1, h1, z2, out


model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

# Training
def train(epoch):
    model.train()
    z1, h1, z2, out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def evaluate(split_mask):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)
        logits = out
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1).cpu().numpy()
        y_true = data.y.cpu().numpy()
        mask = split_mask.cpu().numpy()

        y_true_masked = y_true[mask]
        preds_masked = preds[mask]
        probs_masked = probs.cpu().numpy()[mask]

        acc = accuracy_score(y_true_masked, preds_masked)
        f1 = f1_score(y_true_masked, preds_masked, average='macro')
        prec = precision_score(y_true_masked, preds_masked, average='macro', zero_division=0)
        rec = recall_score(y_true_masked, preds_masked, average='macro', zero_division=0)
        # ROC AUC (one-vs-rest) may fail for multiclass with small classes; wrap in try
        try:
            roc = roc_auc_score(pd.get_dummies(y_true_masked), probs_masked, average='macro', multi_class='ovr')
        except Exception:
            roc = float('nan')

        return {'acc': acc, 'f1': f1, 'prec': prec, 'rec': rec, 'roc': roc}

# Run training loop
best_val = 0.0
history = {'train_loss': []}
for epoch in range(1, 201):
    loss = train(epoch)
    history['train_loss'].append(loss)
    if epoch % 10 == 0:
        val_metrics = evaluate(data.val_mask)
        test_metrics = evaluate(data.test_mask)
        print(f"Epoch {epoch:03d} Loss {loss:.4f} Val Acc {val_metrics['acc']:.4f} Test Acc {test_metrics['acc']:.4f}")
        if val_metrics['acc'] > best_val:
            best_val = val_metrics['acc']
            # Save best checkpoint
            ckpt_path = os.path.join(OUT_DIR, 'gcn_cora_ckpt.pth')
            torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'epoch': epoch}, ckpt_path)

# Final evaluation and save checkpoint
final_metrics = {
    'train': evaluate(data.train_mask),
    'val': evaluate(data.val_mask),
    'test': evaluate(data.test_mask),
}

# Save final checkpoint
final_ckpt = os.path.join(OUT_DIR, 'gcn_cora_ckpt_final.pth')
torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'epoch': epoch}, final_ckpt)

# Save metrics
metrics_path = os.path.join(OUT_DIR, 'metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(final_metrics, f, indent=2)

# Save a CSV summary
rows = []
for split, m in final_metrics.items():
    row = {'split': split, **m}
    rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'metrics_summary.csv'), index=False)

# Compute relevance scores on original input and save
R_input = compute_lrp_gcn(model, data, device=device)
relevance_path = os.path.join(OUT_DIR, 'cora_relevance_scores.csv')
import pandas as pd
pd.DataFrame(R_input.numpy()).to_csv(relevance_path, index=True)

print('\nSaved checkpoint(s) and metrics to', OUT_DIR)
print('Relevance saved to', relevance_path)
