import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import numpy as np
import pandas as pd
from utils import save_tensor, save_json, ensure_dir
from utils import compute_metrics

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is not None:
            mask = mask.to(x.device)
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x = x * mask
            else:
                x = x * mask
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


def lrp_relevance(model, data, eps=1e-6):
    """
    Memory-efficient LRP: compute relevance at input per node to avoid creating large
    intermediate tensors of shape [N, hidden, in_feats].
    """
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = model.conv1.lin.weight.detach()
    W2 = model.conv2.lin.weight.detach()

    device = data.x.device
    W1 = W1.to(device)
    W2 = W2.to(device)

    R_out = out.clone().detach()

    # Layer 2: output -> hidden (vectorized - small)
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    # C2 shape [N, out_feats, hidden_dim]
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden -> input (memory-efficient per-node computation)
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1

    N = data.x.shape[0]
    in_feats = data.x.shape[1]
    R_input_list = []

    # Move small tensors to CPU for per-node loop if device is cuda to reduce GPU memory pressure
    # but keep computations on same device as data.x
    for i in range(N):
        # shapes: x_i [in_feats], W1 [hidden, in_feats]
        x_i = data.x[i]  # [in_feats]
        z1_i = z1_activated[i]  # [hidden]
        Z1_i = z1_i + eps
        delta1_i = delta1[i]
        R_hidden_i = R_hidden[i]

        # Compute C1_i = W1 * x_i (broadcast multiply): shape [hidden, in_feats]
        # W1: [hidden, in_feats]
        C1_i = W1 * x_i.unsqueeze(0)

        # contribution: ((C1_i / Z1_i[:,None]) * R_hidden_i[:,None] * delta1_i[:,None]).sum(dim=0)
        numer = (C1_i / Z1_i.unsqueeze(-1)) * R_hidden_i.unsqueeze(-1) * delta1_i.unsqueeze(-1)
        R_input_i = numer.sum(dim=0)  # [in_feats]
        R_input_list.append(R_input_i)

    R_input = torch.stack(R_input_list, dim=0)  # [N, in_feats]

    scale_factor1 = R_hidden.sum() / (R_input.sum() + eps)
    R_input = R_input * scale_factor1

    # Normalize per node
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_in_norm = R_input / (node_sums + eps)
    R_in_norm = R_in_norm * (total_relevance / (R_in_norm.sum() + eps))
    R_in_norm = R_in_norm / (R_in_norm.std(dim=0, keepdim=True) + 1e-6)


    return R_in_norm.cpu()


def train_and_save(epochs=200, lr=0.01, hidden=64, out_dir='results'):
    ensure_dir(out_dir)
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='Citeseer')
    data = dataset[0].to(DEVICE)

    model = GCN(dataset.num_node_features, hidden, dataset.num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        # Use raw logits (z2) for loss
        loss = F.cross_entropy(z2[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, out_eval = model(data.x, data.edge_index)
            logits = out_eval.cpu().numpy()
            y = data.y.cpu().numpy()
            train_metrics = compute_metrics(logits, y, mask=data.train_mask.cpu().numpy())
            val_metrics = compute_metrics(logits, y, mask=data.val_mask.cpu().numpy())
            test_metrics = compute_metrics(logits, y, mask=data.test_mask.cpu().numpy())

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} Loss: {loss.item():.4f} Val Acc: {val_metrics['accuracy']:.4f} Test Acc: {test_metrics['accuracy']:.4f}")

        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_state = {
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
            }

    # Save checkpoint
    ckpt_path = os.path.join(out_dir, 'gcn_citeseer_ckpt.pth')
    save_tensor(ckpt_path, best_state)
    print(f"Saved checkpoint to {ckpt_path}")

    # Compute final outputs and metrics on best model
    model.load_state_dict(best_state['model_state'])
    model.eval()
    with torch.no_grad():
        _, _, _, out_final = model(data.x, data.edge_index)
    logits = out_final.cpu().numpy()
    y = data.y.cpu().numpy()
    metrics = {
        'train': compute_metrics(logits, y, mask=data.train_mask.cpu().numpy()),
        'val': compute_metrics(logits, y, mask=data.val_mask.cpu().numpy()),
        'test': compute_metrics(logits, y, mask=data.test_mask.cpu().numpy()),
    }

    save_json(metrics, os.path.join(out_dir, 'original_metrics.json'))
    print("Saved original metrics to original_metrics.json")

    # Compute LRP relevance and save
    R_in = lrp_relevance(model, data)
    rpath = os.path.join(out_dir, 'relevance_scores.pt')
    save_tensor(rpath, R_in)
    print(f"Saved relevance scores to {rpath}")

    # Also save relevance scores as CSV (vectorized)
    csv_path = os.path.join(out_dir, 'citeseer_relevance_scores_vectorized.csv')
    pd.DataFrame(R_in.numpy()).to_csv(csv_path, index=True)
    print(f"Saved relevance CSV to {csv_path}")

    return ckpt_path, metrics, rpath


if __name__ == '__main__':
    train_and_save()
