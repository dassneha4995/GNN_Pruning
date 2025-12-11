import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            mask = mask.to(x.device)
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask
        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out
