import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import label_binarize


# ----- Config -----
ROOT = os.path.join(os.getcwd(), "CiteSeer")
CKPT_DIR = os.path.join(os.getcwd(), "checkpoints")
RESULTS_DIR = os.path.join(os.getcwd(), "results")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EPOCHS = 200
LR = 0.01
WEIGHT_DECAY = 5e-4
HIDDEN = 64


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


def evaluate_logits(logits, labels, mask=None):
    if mask is None:
        mask = torch.ones(labels.size(0), dtype=torch.bool)
    probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y_true = labels.cpu().numpy()
    mask = mask.cpu().numpy()

    acc = accuracy_score(y_true[mask], preds[mask])
    prec, recall, f1, _ = precision_recall_fscore_support(y_true[mask], preds[mask], average='macro', zero_division=0)

    # ROC AUC (macro) - requires binarized labels
    try:
        classes = np.arange(probs.shape[1])
        y_bin = label_binarize(y_true[mask], classes=classes)
        roc = roc_auc_score(y_bin, probs[mask], average='macro', multi_class='ovr')
    except Exception:
        roc = None

    return {
        'accuracy': float(acc),
        'precision_macro': float(prec),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'roc_auc_macro': None if roc is None else float(roc),
    }


def compute_lrp_relevance(model, data, eps=1e-6):
    model.eval()
    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)

    with torch.no_grad():
        # forward to get intermediate activations
        z1 = model.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = model.conv2(h1, edge_index)
        out = F.relu(z2)

    # weights
    W1 = model.conv1.lin.weight.detach()
    W2 = model.conv2.lin.weight.detach()

    R_out = out.detach()

    # Layer 2: output -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden -> input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # normalize per node and re-scale to total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu().numpy()


def main():
    dataset = Planetoid(root=ROOT, name='CiteSeer')
    data = dataset[0].to(DEVICE)

    model = GCN(dataset.num_node_features, HIDDEN, dataset.num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val = 0.0
    best_state = None

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            # validation metric for early saving
            val_metrics = evaluate_logits(logits, data.y, data.val_mask)
            val_acc = val_metrics['accuracy']
            if val_acc > best_val:
                best_val = val_acc
                best_state = {
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_metrics': val_metrics,
                }

        if epoch % 20 == 0 or epoch == 1:
            train_m = evaluate_logits(logits, data.y, data.train_mask)
            test_m = evaluate_logits(logits, data.y, data.test_mask)
            print(f"Epoch {epoch:03d}  loss={loss.item():.4f}  train_acc={train_m['accuracy']:.4f}  val_acc={val_acc:.4f}  test_acc={test_m['accuracy']:.4f}")

    # save best checkpoint
    ckpt_path = os.path.join(CKPT_DIR, 'gcn_citeseer_ckpt.pth')
    torch.save(best_state, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    # Evaluate and save original metrics
    model.load_state_dict(best_state['model_state'])
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)

    metrics = {
        'train': evaluate_logits(logits, data.y, data.train_mask),
        'val': evaluate_logits(logits, data.y, data.val_mask),
        'test': evaluate_logits(logits, data.y, data.test_mask),
    }

    metrics_path = os.path.join(RESULTS_DIR, 'original_metrics.json')
    with open(metrics_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # compute and save relevance scores
    R_input = compute_lrp_relevance(model, data)
    rel_csv = os.path.join(RESULTS_DIR, 'relevance_scores_vectorized.csv')
    np.save(os.path.join(RESULTS_DIR, 'relevance_scores.npy'), R_input)
    # also save as CSV (can be large)
    import pandas as pd
    pd.DataFrame(R_input).to_csv(rel_csv, index=True)
    print(f"Saved relevance scores to {rel_csv} and .npy")


if __name__ == '__main__':
    main()
