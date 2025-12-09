import os
import torch
from torch_geometric.datasets import Planetoid

def create_and_save_splits(root='Cora', seed=42, train_frac=0.8, val_frac=0.1):
    dataset = Planetoid(root=root, name='Cora')
    data = dataset[0]
    num_nodes = data.num_nodes
    torch.manual_seed(seed)
    perm = torch.randperm(num_nodes)
    train_end = int(train_frac * num_nodes)
    val_end = int((train_frac + val_frac) * num_nodes)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[perm[:train_end]] = True
    val_mask[perm[train_end:val_end]] = True
    test_mask[perm[val_end:]] = True

    os.makedirs('splits', exist_ok=True)
    torch.save(train_mask, os.path.join('splits', 'train_mask.pt'))
    torch.save(val_mask, os.path.join('splits', 'val_mask.pt'))
    torch.save(test_mask, os.path.join('splits', 'test_mask.pt'))

    print(f"Saved splits to 'splits/' (train={train_mask.sum().item()}, val={val_mask.sum().item()}, test={test_mask.sum().item()})")


if __name__ == '__main__':
    create_and_save_splits()
