import matplotlib.pyplot as plt
import numpy as np


def plot_categorical(samples, labels=None):
    """
    Bar plot для категориальных данных
    """

    n = len(samples)

    if labels is None:
        labels = [f"Group {i + 1}" for i in range(n)]

    plt.figure(figsize=(6 * n, 6))

    for i, (s, labels) in enumerate(zip(samples, labels)):
        values, counts = np.unique(s, return_counts=True)

        plt.subplot(1, n, i + 1)
        plt.bar(values.astype(str), counts)
        plt.title(f"Counts: {labels}")
        plt.xlabel("Category")
        plt.ylabel("Count")
    plt.tight_layout()
    plt.show()
