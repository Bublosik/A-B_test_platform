from typing import Callable
from ab.context import (
    ABContext,
    DataType,
    Dependency,
    Distribution,
    Variance
)


LARGE_SAMPLE_N = 30


def _get_alternative(ctx: ABContext) -> str:
    if ctx.alternative == ctx.alternative.LESS:
        return "less"
    if ctx.alternative == ctx.alternative.GREATER:
        return "greater"
    return "two-sided"


def _can_use_parametric_test(ctx: ABContext) -> bool:
    """
    Можно ли использовать параметрический тест
    (нормальность ИЛИ ЦПТ).
    """

    if ctx.distribution == Distribution.NORMAL:
        return True

    if ctx.sample_sizes is not None:
        if min(ctx.sample_sizes) >= LARGE_SAMPLE_N:
            return True  # ЦПТ

    return False


class TestNotFoundError(Exception):
    """Не удалось подобрать статистический критерий."""
    pass


def select_test(ctx: ABContext) -> Callable:
    """
    Выбирает статистический критерий на основе контекста.
    """

    # 1. Ручной выбор пользователя
    if ctx.forced_test is not None:
        return ctx.forced_test

    # 2. Тип данных
    if ctx.data_type == DataType.QUANTITATIVE:
        return _select_quantitative_test(ctx)

    if ctx.data_type == DataType.CATEGORICAL:
        return _select_categorical_test(ctx)

    raise TestNotFoundError("Unsupported data type")


def _select_quantitative_test(ctx: ABContext) -> Callable:
    """
    Выбор теста для количественных данных.
    """

    if ctx.dependency == Dependency.INDEPENDENT:
        return _independent_quantitative(ctx)

    if ctx.dependency == Dependency.DEPENDENT:
        return _dependent_quantitative(ctx)

    raise TestNotFoundError("Unknown dependency type")


def _independent_quantitative(ctx: ABContext) -> Callable:
    """
    Независимые количественные выборки.
    """

    # 2 группы
    if ctx.groups == 2:
        return _independent_two_groups(ctx)

    # Более 2 групп
    if ctx.groups > 2:
        return _independent_many_groups(ctx)

    raise TestNotFoundError("Invalid number of groups")


def _independent_two_groups(ctx: ABContext) -> Callable:
    """
    Две независимые количественные выборки.
    """

    alt = _get_alternative(ctx)

    if _can_use_parametric_test(ctx):

        from scipy.stats import ttest_ind
        if ctx.variance == Variance.EQUAL:
            fn = lambda a, b: ttest_ind(a, b, alternative=alt)
            fn.__name__ = "ttest_ind"
            return fn

        fn = lambda a, b: ttest_ind(a, b, equal_var=False, alternative=alt)
        fn.__name__ = "welch_ttest"
        return fn

    # Ненормальное или неизвестное распределение
    from scipy.stats import mannwhitneyu
    fn = lambda a, b: mannwhitneyu(a, b, alternative=alt)
    fn.__name__ = "mannwhitneyu"
    return fn


def _independent_many_groups(ctx: ABContext) -> Callable:
    """
    Более двух независимых количественных выборок.
    """

    if _can_use_parametric_test(ctx):

        if ctx.variance == Variance.EQUAL:
            from scipy.stats import f_oneway
            return f_oneway

        from scipy.stats import alexandergovern
        return alexandergovern

    from scipy.stats import kruskal
    return kruskal


def _dependent_quantitative(ctx: ABContext) -> Callable:
    """
    Зависимые количественные выборки.
    """

    alt = _get_alternative(ctx)

    # 2 группы
    if ctx.groups == 2:

        if _can_use_parametric_test(ctx):
            from scipy.stats import ttest_rel
            fn = lambda a, b: ttest_rel(a, b, alternative=alt)
            fn.__name__ = "ttest_rel"
            return fn

        from scipy.stats import wilcoxon
        fn = lambda a, b: wilcoxon(a, b, alternative=alt)
        fn.__name__ = "wilcoxon"
        return fn

    # Более 2 групп
    if ctx.groups > 2:

        if ctx.distribution == Distribution.NORMAL:
            raise TestNotFoundError(
                "Repeated-measures ANOVA is not supported yet. "
                "Use statsmodels AnovaRM."
            )

        from scipy.stats import friedmanchisquare
        return friedmanchisquare

    raise TestNotFoundError("Invalid number of groups")


def _select_categorical_test(ctx: ABContext) -> Callable:
    """
    Выбор теста для категориальных данных.
    """

    if ctx.dependency == Dependency.INDEPENDENT:
        return _independent_categorical(ctx)

    if ctx.dependency == Dependency.DEPENDENT:
        return _dependent_categorical(ctx)

    raise TestNotFoundError("Unknown dependency type")


def _independent_categorical(ctx: ABContext) -> Callable:
    """
    Независимые категориальные выборки.
    """

    # 2 группы
    if ctx.groups == 2:
        from scipy.stats import chi2_contingency, fisher_exact

        def chi2_or_fisher(a, b):
            import numpy as np

            table = np.array([
                [a.sum(), len(a) - a.sum()],
                [b.sum(), len(b) - b.sum()]
            ])

            chi2, p, dof, expected = chi2_contingency(table)

            if (expected < 5).any():
                return fisher_exact(table)

            return chi2_contingency(table)

        chi2_or_fisher.__name__ = "chi2_or_fisher"
        return chi2_or_fisher

    # >2 групп
    if ctx.groups > 2:

        def chi2_multigroup(*samples):
            from scipy.stats import chi2_contingency
            import numpy as np

            table = np.array([
                [np.sum(s), len(s) - np.sum(s)]
                for s in samples
            ])

            return chi2_contingency(table)

        chi2_multigroup.__name__ = "chi2_contingency_multigroup"
        return chi2_multigroup

    raise TestNotFoundError("Invalid number of groups")


def _dependent_categorical(ctx: ABContext) -> Callable:
    """
    Зависимые категориальные выборки.
    """

    # 2 группы
    if ctx.groups == 2:
        from statsmodels.stats.contingency_tables import mcnemar
        return mcnemar

    # >2 групп
    if ctx.groups > 2:
        from statsmodels.stats.contingency_tables import cochrans_q
        return cochrans_q

    raise TestNotFoundError("Invalid number of groups")
