import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch_geometric.datasets import Planetoid
from lrp_utils import GCN, compute_LRP, evaluate_metrics


def load_splits():
    splits_dir = 'splits'
    if os.path.exists(splits_dir):
        train_mask = torch.load(os.path.join(splits_dir, 'train_mask.pt'))
        val_mask = torch.load(os.path.join(splits_dir, 'val_mask.pt'))
        test_mask = torch.load(os.path.join(splits_dir, 'test_mask.pt'))
        return train_mask, val_mask, test_mask
    return None, None, None


def train(model, data, train_mask, epochs=200, lr=0.01, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        _, _, _, out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs}, loss={loss.item():.4f}")


def main():
    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]

    train_mask, val_mask, test_mask = load_splits()
    if train_mask is None:
        # create splits if not present
        from create_splits import create_and_save_splits
        create_and_save_splits()
        train_mask, val_mask, test_mask = load_splits()

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    model = GCN(dataset.num_node_features, 16, dataset.num_classes)
    train(model, data, data.train_mask, epochs=200)

    # Save checkpoint
    ckpt_path = 'gcn_cora_ckpt.pt'
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    # Compute metrics
    m_train = evaluate_metrics(model, data.x, data.edge_index, data.y, data.train_mask)
    m_val = evaluate_metrics(model, data.x, data.edge_index, data.y, data.val_mask)
    m_test = evaluate_metrics(model, data.x, data.edge_index, data.y, data.test_mask)

    df = pd.DataFrame([{'split':'train', **m_train}, {'split':'val', **m_val}, {'split':'test', **m_test}])
    df.to_csv('original_metrics.csv', index=False)
    print('Saved original_metrics.csv')

    # Compute and save relevance
    R_input = compute_LRP(model, data)
    pd.DataFrame(R_input.numpy()).to_csv('original_relevance.csv', index=True)
    print('Saved original_relevance.csv')


if __name__ == '__main__':
    main()
