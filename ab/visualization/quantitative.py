import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats


def plot_quantitative(samples, labels=None):
    """
    Histogram + QQ-plot + Boxplot
    """

    n = len(samples)

    if labels is None:
        labels = [f"Group {i + 1}" for i in range(n)]

    fig, axes = plt.subplots(
        nrows=3,
        ncols=n,
        figsize=(6 * n, 12),
        squeeze=False
    )

    for i, (s, label) in enumerate(zip(samples, labels)):

        # ---------- Histogram ----------
        ax_hist = axes[0, i]
        sns.histplot(s, bins=20, kde=True, ax=ax_hist)
        ax_hist.set_title(f"Histogram: {label}")
        ax_hist.set_xlabel("Value")
        ax_hist.set_ylabel("Frequency")

        # ---------- QQ-plot ----------
        ax_qq = axes[1, i]
        stats.probplot(s, dist="norm", plot=ax_qq)
        ax_qq.set_title(f"QQ-plot: {label}")

        # ---------- Boxplot ----------
        ax_box = axes[2, i]
        sns.boxplot(x=s, ax=ax_box, orient="h")
        ax_box.set_title(f"Boxplot: {label}")
        ax_box.set_xlabel("Value")

    plt.tight_layout()
    plt.show()
