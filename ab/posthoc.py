from typing import Any, Dict, Sequence
import numpy as np
import pandas as pd

from ab.context import ABContext


def run_posthoc(
        ctx: ABContext,
        samples: Sequence[np.ndarray],
        alpha: float = 0.05
) -> Dict[str, Any] | None:

    if ctx.groups <= 2:
        return None

    test = getattr(ctx, "test_name", None)
    if test is None:
        return None

    """
    Количественные данные.
    """
    if test in ("f_oneway", "anova"):
        return _tukey_hsd(samples, alpha)
    if test == "kruskal":
        return _dunn_test(samples, alpha)

    """
    Категориальные данные.
    """
    if test == "chi2_contingency":
        return None

    return None


# ---------------------------------------------------------------------
# Реализации
# ---------------------------------------------------------------------


def _tukey_hsd(samples, alpha):
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    data = np.concatenate(samples)
    groups = np.concatenate([
        np.repeat(f"G{i + 1}", len(s))
        for i, s in enumerate(samples)
    ])

    res = pairwise_tukeyhsd(
        endog=data,
        groups=groups,
        alpha=alpha
    )

    return {
        "method": "tukey_hsd",
        "results": res.summary(),
        "results_obj": res
    }


def _dunn_test(samples, alpha):
    import scikit_posthocs as sp

    data = np.concatenate(samples)
    groups = np.concatenate([
        np.repeat(f"G{i + 1}", len(s))
        for i, s in enumerate(samples)
    ])

    df = pd.DataFrame({
        "value": data,
        "group": groups
    })

    pvals = sp.posthoc_dunn(
        df,
        val_col="value",
        group_col="group",
        p_adjust="holm"
    )

    return {
        "method": "dunn",
        "results": pvals
    }
