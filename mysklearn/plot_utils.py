import matplotlib.pyplot as plt
import numpy as np


def bar_chart(labels, counts, title, xlabel, ylabel, fname=None):
    """Draws a bar chart (optionally saving it to fname)."""
    plt.figure(figsize=(8, 4))
    plt.bar(labels, counts)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname)
    plt.show()


def histogram(values, bins, title, xlabel, fname=None):
    """Draws a frequency histogram (optionally saving it to fname)."""
    plt.figure(figsize=(8, 4))
    plt.hist(values, bins=bins, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of sets")
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname)
    plt.show()


def scatter_plot(x, y, title, xlabel, ylabel, fname=None):
    """Draws a log-log scatter plot (optionally saving it to fname)."""
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, s=6, alpha=0.3)
    plt.xscale("log")
    plt.yscale("log")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname)
    plt.show()


def line_chart(x, y, title, xlabel, ylabel, fname=None):
    """Draws a line chart with point markers (optionally saving it to fname)."""
    plt.figure(figsize=(8, 4))
    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname)
    plt.show()


def grouped_bar_chart(groups, series, title, xlabel, ylabel, fname=None):
    """Draws side-by-side bars for each group.

    Args:
        groups(list of str): the x-axis categories
        series(dict of str:list of int): series name -> one count per group
    """
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    plt.figure(figsize=(10, 5))
    for i, (name, values) in enumerate(series.items()):
        plt.bar(x + i * width, values, width, label=name)
    plt.xticks(x + width * (len(series) - 1) / 2, groups, rotation=45, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname)
    plt.show()