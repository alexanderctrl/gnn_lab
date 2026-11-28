import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.figure import Figure
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx


def visualize_graph(graph: Data) -> Figure:
    """Return a figure showing the graph's node indices and edges.

    Args:
        graph (Data): A PyTorch Geometric Data object representing the graph.

    Returns:
        Figure: A Matplotlib Figure object showing the graph.
    """
    network = to_networkx(graph, to_undirected=graph.is_undirected())
    fig, ax = plt.subplots()
    nx.draw_networkx(network, pos=nx.spring_layout(network, k=0.5, seed=42), ax=ax)
    ax.set_axis_off()
    return fig


def plot_loss(losses: list[float]) -> Figure:
    """Return a figure showing the training loss over epochs.

    Args:
        losses (list[float]): A list of training loss values.

    Returns:
        Figure: A Matplotlib Figure object showing the training loss.
    """
    fig, ax = plt.subplots()
    ax.plot(losses, label="Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Over Epochs")
    ax.legend()
    return fig


def plot_accuracy(
    train_accs: list[float],
    test_accs: list[float],
    val_accs: list[float] | None = None,
) -> Figure:
    """Return a figure showing the training, (optional) validation and test accuracy over epochs.

    Args:
        train_accs (list[float]): A list of training accuracy values.
        test_accs (list[float]): A list of test accuracy values.
        val_accs (list[float] | None): An optional list of validation accuracy values.

    Returns:
        Figure: A Matplotlib Figure object showing the accuracy.
    """
    fig, ax = plt.subplots()
    ax.plot(train_accs, label="Training Accuracy")
    if val_accs is not None:
        ax.plot(val_accs, label="Validation Accuracy")
    ax.plot(test_accs, label="Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    title = (
        "Training, Validation and Test" if val_accs is not None else "Training and Test"
    )
    ax.set_title(f"{title} Accuracy Over Epochs")
    ax.legend()
    return fig
