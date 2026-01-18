import numpy as np
from scipy import stats
from ab.context import ABContext, Distribution, Variance

SHAPIRO_MAX_N = 5000
DEFAULT_ALPHA = 0.05


def check_all_normality(
    *samples: np.ndarray,
    alpha: float = DEFAULT_ALPHA
) -> Distribution:
    """
    Проверка нормальности для всех выборок.
    """

    results = []

    for s in samples:
        result = check_normality(s, alpha=alpha)
        results.append(result)

    if Distribution.NON_NORMAL in results:
        return Distribution.NON_NORMAL

    if Distribution.UNKNOWN in results:
        return Distribution.UNKNOWN

    return Distribution.NORMAL


def check_normality(
        sample: np.ndarray,
        alpha: float = DEFAULT_ALPHA
) -> Distribution:
    """
    Проверка нормальности распределения.
    Используется критерий Шапиро–Уилка.
    """

    sample = np.asarray(sample)
    sample = sample[~np.isnan(sample)]

    if len(sample) < 3 or len(sample) > SHAPIRO_MAX_N:
        return Distribution.UNKNOWN

    stat, p_value = stats.shapiro(sample)

    if p_value >= alpha:
        return Distribution.NORMAL
    return Distribution.NON_NORMAL


def check_variance_homogeneity(
        *samples: np.ndarray,
        alpha: float = DEFAULT_ALPHA
) -> Variance:
    """
    Проверка равенства дисперсий.
    Используется критерий Левена.
    """

    clean_samples = []
    for s in samples:
        s = np.asarray(s)
        s = s[~np.isnan(s)]
        if len(s) < 2:
            return Variance.UNKNOWN
        clean_samples.append(s)

    stat, p_value = stats.levene(*clean_samples)

    if p_value >= alpha:
        return Variance.EQUAL
    return Variance.UNEQUAL


def run_diagnostics(
        ctx: ABContext,
        *samples: np.ndarray,
        alpha: float = DEFAULT_ALPHA
) -> ABContext:
    """
    Запускает диагностику и заполняет контекст.
    """

    # Диагностика распределения
    ctx.distribution = check_all_normality(*samples, alpha=alpha)

    # Диагностика дисперсий
    if len(samples) > 1:
        ctx.variance = check_variance_homogeneity(*samples, alpha=alpha)
    else:
        ctx.variance = Variance.UNKNOWN

    return ctx
