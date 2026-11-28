import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, GraphConv, global_mean_pool


class GCNLayer(nn.Module):
    """Graph Convolutional Network (GCN) layer.

    Args:
        in_channels (int): Number of input features.
        out_channels (int): Number of output features.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        nn.init.xavier_uniform_(self.lin.weight)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def _normalized_adj(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """Compute the normalized adjacency matrix.

        Args:
            edge_index (torch.Tensor): Edge indices of shape (2, num_edges).
            num_nodes (int): Number of nodes in the graph.

        Returns:
            torch.Tensor: Normalized adjacency matrix of shape (num_nodes, num_nodes).
        """
        row, col = edge_index
        adj = torch.zeros((num_nodes, num_nodes), device=edge_index.device)
        adj[row, col] = 1
        adj.fill_diagonal_(1)

        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.rsqrt()
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0

        return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        normalized_adj = self._normalized_adj(edge_index, x.size(0))
        return normalized_adj @ self.lin(x) + self.bias


class GCNFromScratch(nn.Module):
    """Graph Convolutional Network (GCN) for graph classification from scratch.

    Args:
        in_channels (int): Number of input features.
        hidden_channels (int): Number of hidden features.
        num_classes (int): Number of classes for graph classification.
    """

    def __init__(
        self, in_channels: int, hidden_channels: int, num_classes: int
    ) -> None:
        super().__init__()
        self.conv1 = GCNLayer(in_channels, hidden_channels)
        self.conv2 = GCNLayer(hidden_channels, hidden_channels)
        self.conv3 = GCNLayer(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.relu = nn.ReLU()

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        # 1. Obtain node embeddings
        x = self.relu(self.conv1(x, edge_index))
        x = self.relu(self.conv2(x, edge_index))
        x = self.relu(self.conv3(x, edge_index))

        # 2. Readout layer (mean pooling)
        x = global_mean_pool(x, batch)

        # 3. Apply the final classifier
        x = F.dropout(x, p=0.2, training=self.training)
        return self.classifier(x)


class GCN(nn.Module):
    """Graph Convolutional Network (GCN) for graph classification using PyTorch Geometric layers.

    Args:
        in_channels (int): Number of input features.
        hidden_channels (int): Number of hidden features.
        num_classes (int): Number of classes for graph classification.
        conv_type (str): Type of convolution layer to use: "gcn" for GCNConv or "graph"
            for GraphConv.

    Raises:
        ValueError: If ``conv_type`` is not "gcn" or "graph".
    """

    def __init__(
        self, in_channels: int, hidden_channels: int, num_classes: int, conv_type: str
    ) -> None:
        super().__init__()

        if conv_type == "gcn":
            conv_layer = GCNConv
        elif conv_type == "graph":
            conv_layer = GraphConv
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

        self.conv1 = conv_layer(in_channels, hidden_channels)
        self.conv2 = conv_layer(hidden_channels, hidden_channels)
        self.conv3 = conv_layer(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.relu = nn.ReLU()

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        # 1. Obtain node embeddings
        x = self.relu(self.conv1(x, edge_index))
        x = self.relu(self.conv2(x, edge_index))
        x = self.relu(self.conv3(x, edge_index))

        # 2. Readout layer (mean pooling)
        x = global_mean_pool(x, batch)

        # 3. Apply the final classifier
        x = F.dropout(x, p=0.2, training=self.training)
        return self.classifier(x)


class NodeGCNFromScratch(nn.Module):
    """Two-layer GCN for node classification from scratch (Kipf & Welling, 2017).

    Unlike the graph classification models, there is no pooling step: every node
    gets its own prediction.

    Args:
        in_channels (int): Number of input features.
        hidden_channels (int): Number of hidden features.
        num_classes (int): Number of node classes.
        dropout (float): Dropout probability applied to the input of each layer.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv1 = GCNLayer(in_channels, hidden_channels)
        self.conv2 = GCNLayer(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class NodeGCN(nn.Module):
    """Two-layer GCN for node classification using PyTorch Geometric layers.

    Args:
        in_channels (int): Number of input features.
        hidden_channels (int): Number of hidden features.
        num_classes (int): Number of node classes.
        conv_type (str): Type of convolution layer to use: "gcn" for GCNConv or "graph"
            for GraphConv.
        dropout (float): Dropout probability applied to the input of each layer.

    Raises:
        ValueError: If ``conv_type`` is not "gcn" or "graph".
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        conv_type: str,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        if conv_type == "gcn":
            conv_layer = GCNConv
        elif conv_type == "graph":
            conv_layer = GraphConv
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

        self.conv1 = conv_layer(in_channels, hidden_channels)
        self.conv2 = conv_layer(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
