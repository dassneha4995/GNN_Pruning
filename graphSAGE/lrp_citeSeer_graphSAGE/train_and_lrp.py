#!/usr/bin/env python3
import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import pandas as pd
import numpy as np


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


def compute_metrics(y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    try:
        roc = roc_auc_score(pd.get_dummies(y_true), y_proba, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc
    }


def compute_lrp(model, data, device, eps=1e-6):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = model.conv1.lin_l.weight.detach().to(device)
    W2 = model.conv2.lin_l.weight.detach().to(device)

    R_out = out.clone().detach()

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
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu()


def train_and_save(checkpoint_path='graphsage_citeseer_ckpt.pth', rel_path='citeseer_relevance_scores_vectorized.csv'):
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='CiteSeer')
    data = dataset[0]

    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_loss = float('inf')
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
        # use cross entropy on logits (z2) — z2 is raw before relu; we used relu in forward, so compute logits by removing relu effect
        # We'll use z2 as logits proxy
        logits = z2
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask].to(device))
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                _, _, z2_eval, out_eval = model(data.x.to(device), data.edge_index.to(device))
                probs = F.softmax(z2_eval, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)

                test_idx = data.test_mask.cpu().numpy()
                y_true = data.y.cpu().numpy()[test_idx]
                y_pred = preds[test_idx]
                y_proba = probs[test_idx]

                metrics = compute_metrics(y_true, y_pred, y_proba)
                print(f"Epoch {epoch:03d}  loss: {loss.item():.4f}  test_acc: {metrics['accuracy']:.4f}")

    # Save checkpoint
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    # Final evaluation and metrics saved
    model.eval()
    with torch.no_grad():
        _, _, z2_eval, out_eval = model(data.x.to(device), data.edge_index.to(device))
        probs = F.softmax(z2_eval, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        test_idx = data.test_mask.cpu().numpy()
        y_true = data.y.cpu().numpy()[test_idx]
        y_pred = preds[test_idx]
        y_proba = probs[test_idx]

        metrics = compute_metrics(y_true, y_pred, y_proba)
        dfm = pd.DataFrame([metrics])
        dfm.to_csv('original_metrics.csv', index=False)
        print('Saved original metrics to original_metrics.csv')

    # Compute and save relevance scores
    R_input = compute_lrp(model, data, device)
    pd.DataFrame(R_input.numpy()).to_csv(rel_path, index=True)
    print(f"Saved relevance scores to {rel_path}")


if __name__ == '__main__':
    train_and_save()
