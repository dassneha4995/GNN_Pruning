import os
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import BAShapes
from model_and_utils import GraphSAGE, compute_relevance, compute_metrics


def _ensure_masks(data):
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        torch.manual_seed(42)
        n = data.num_nodes
        perm = torch.randperm(n)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
    else:
        data.train_mask = data.train_mask.bool()
        if hasattr(data, 'val_mask'):
            data.val_mask = data.val_mask.bool()
        if hasattr(data, 'test_mask'):
            data.test_mask = data.test_mask.bool()


def train(epochs=200, lr=0.01, weight_decay=5e-4, device=torch.device('cpu')):
    dataset = BAShapes()
    data = dataset[0]

    _ensure_masks(data)
    data = data.to(device)

    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, logits = model(data.x, data.edge_index)
            train_metrics = compute_metrics(data.y[data.train_mask], logits[data.train_mask])
            val_metrics = compute_metrics(data.y[data.val_mask], logits[data.val_mask])

        if val_metrics['f1'] > best_val:
            best_val = val_metrics['f1']
            best_state = model.state_dict()

        if epoch % 20 == 0:
            print(f'Epoch {epoch:03d} Loss {loss.item():.4f} Train F1 {train_metrics["f1"]:.4f} Val F1 {val_metrics["f1"]:.4f}')

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save checkpoint
    ckpt = {'model_state_dict': model.state_dict()}
    torch.save(ckpt, 'graphsage_ckpt.pt')

    # compute final metrics and relevance
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(data.x, data.edge_index)

    test_metrics = compute_metrics(data.y[data.test_mask], logits[data.test_mask])
    with open('metrics_original.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)

    R = compute_relevance(model, data, device=device)
    import pandas as pd
    pd.DataFrame(R.detach().cpu().numpy()).to_csv('relevance_original.csv')

    print('Training complete. Test metrics:', test_metrics)
    return model, data, test_metrics


if __name__ == '__main__':
    train()
import os
import json
import torch
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
from torch_geometric.datasets import BAShapes
from model_and_utils import GraphSAGE, compute_relevance, compute_metrics


def train(args=None, epochs=200, lr=0.01, weight_decay=5e-4, ckpt_path='graphsage_ckpt.pt'):
    device = torch.device('cpu')
    dataset = BAShapes()
    data = dataset[0]

    # Ensure masks exist
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        torch.manual_seed(42)
        n = data.num_nodes
        perm = torch.randperm(n)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
    else:
        data.train_mask = data.train_mask.bool()
        if hasattr(data, 'val_mask'):
            data.val_mask = data.val_mask.bool()
        if hasattr(data, 'test_mask'):
            data.test_mask = data.test_mask.bool()

    data = data.to(device)

    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        _, _, _, out = model(data.x, data.edge_index)
        loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        if epoch % 20 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                _, _, _, out_eval = model(data.x, data.edge_index)
                val_loss = loss_fn(out_eval[data.val_mask], data.y[data.val_mask]).item()
            print(f'Epoch {epoch:03d} train_loss={loss.item():.4f} val_loss={val_loss:.4f}')

    torch.save({'model_state_dict': model.state_dict()}, ckpt_path)
    print('Saved checkpoint to', ckpt_path)

    model.eval()
    with torch.no_grad():
        _, _, _, out_final = model(data.x, data.edge_index)

    test_mask = data.test_mask
    metrics = compute_metrics(data.y[test_mask], out_final[test_mask])

    with open('metrics_original.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Saved original metrics to metrics_original.json')

    R_input = compute_relevance(model, data, device=device)
    import pandas as pd
    pd.DataFrame(R_input.detach().cpu().numpy()).to_csv('relevance_original.csv', index=True)
    print('Saved relevance to relevance_original.csv')

    return model, data, metrics


if __name__ == '__main__':
    train()
