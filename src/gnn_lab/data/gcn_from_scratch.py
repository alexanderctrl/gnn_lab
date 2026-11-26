from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, TUDataset

ROOT_DIR = Path(__file__).parent.parent.parent.parent
DATASET_DIR = ROOT_DIR / "datasets"


def load_random_graph(num_nodes: int, num_edges: int) -> Data:
    """Load a random graph with the specified number of nodes and edges.

    Args:
        num_nodes (int): Number of nodes in the graph.
        num_edges (int): Number of edges in the graph.

    Returns:
        Data: A PyTorch Geometric Data object representing the graph.
    """
    x = torch.rand((num_nodes, 1))
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    return Data(x=x, edge_index=edge_index)


def load_enzymes_data() -> TUDataset:
    """Load the ENZYMES dataset as a PyTorch Geometric Data object.

    Returns:
        TUDataset: A PyTorch Geometric TUDataset object representing the ENZYMES dataset.
    """
    dataset = TUDataset(root=str(DATASET_DIR / "ENZYMES"), name="ENZYMES")
    return dataset


def load_cora_data() -> Planetoid:
    """Load the Cora dataset as a PyTorch Geometric Data object.

    Returns:
        TUDataset: A PyTorch Geometric TUDataset object representing the Cora dataset.
    """
    dataset = Planetoid(root=str(DATASET_DIR / "Cora"), name="Cora")
    return dataset
