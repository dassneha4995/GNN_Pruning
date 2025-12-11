import os
import json
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from models import GraphSAGE
from metrics import compute_metrics
from lrp_utils import compute_lrp, save_relevance_csv


def train(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    z1, h1, z2, out = model(data.x, data.edge_index)
    logits = out
    loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
    logits = out
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y = data.y.cpu().numpy()

    # compute metrics on test mask
    test_mask = data.test_mask.cpu().numpy()
    y_true = y[test_mask]
    y_pred = preds[test_mask]
    y_score = probs[test_mask]
    res = compute_metrics(y_true, y_pred, y_score=y_score)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="Cora", help="dataset root folder")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--out", default="output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Planetoid(root=args.root, name="Cora")
    data = dataset[0]
    # move data to device so model and data live on same device
    data = data.to(device)

    model = GraphSAGE(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    os.makedirs(args.out, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        loss = train(model, data, optimizer)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}  Loss: {loss:.4f}")

    # Save checkpoint
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "num_node_features": dataset.num_node_features,
        "num_classes": dataset.num_classes,
    }
    ckpt_path = os.path.join(args.out, "graphsage_checkpoint.pth")
    torch.save(ckpt, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    # Evaluate and save original metrics
    metrics = evaluate(model, data, device)
    metrics_path = os.path.join(args.out, "original_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved original metrics to {metrics_path}")

    # Compute relevance scores and save
    R_input = compute_lrp(model, data, device=device)
    rel_path = os.path.join(args.out, "cora_relevance_scores_vectorized.csv")
    save_relevance_csv(R_input, filename=rel_path)
    print(f"Saved relevance scores to {rel_path}")

    # Save a copy of original input features
    x_path = os.path.join(args.out, "original_input.pt")
    torch.save(data.x.cpu(), x_path)
    print(f"Saved original input to {x_path}")


if __name__ == "__main__":
    main()
