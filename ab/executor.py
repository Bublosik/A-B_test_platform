import numpy as np
from typing import Any, Dict

from ab.context import ABContext, DataType, Posthoc
from ab.diagnostics import run_diagnostics
from ab.selector import select_test, _get_alternative
from ab.results import TestResult
from ab.posthoc import run_posthoc

from ab.validators.quantitative import QuantitativeValidator
from ab.validators.categorical import CategoricalValidator
from ab.validators.base import ValidationError

from ab.visualization.quantitative import plot_quantitative
from ab.visualization.categorical import plot_categorical

TEST_WITHOUT_ALTERNATIVE = {
    'f_oneway',
    'alexandergovern',
    'kruskal',
    'friedmanchisquare',
    'chi2_or_fisher',
    'chi2_contingency',
    'fisher_exact',
    'chi2_contingency_multigroup',
    'mcnemar',
    'cochrans_q'
}


def build_summary(result: Dict[str, Any]) -> str:
    """
    Формирует человекочитаемое описание результата A/B теста.
    """
    ctx: ABContext = result["context"]

    if ctx.forced_test is not None:
        lines = [
            f"Выбранный тест: {result['test_name']}",
            f"Тип альтернативной гипотезы: {ctx.alternative.value}",
            f"Статистика теста: {result['statistic']}",
            f"p-value: {result['p_value']}",
            f"alpha: {result['alpha']}",
            f"Решение: {'H0 отвергается' if result['reject_h0'] else 'H0 не отвергается'}",
        ]

        if result.get("posthoc") is not None:
            lines.append(f"Post-hoc: {result['posthoc']['method']}")
            lines.append(f"Post-hoc result: {result['posthoc']['results']}")
        return "\n".join(lines)

    lines = [
        f"Тип данных: {ctx.data_type.value}",
        f"Тип альтернативной гипотезы: {ctx.alternative.value}",
        f"Зависимость выборок: {ctx.dependency.value}",
        f"Количество групп: {ctx.groups}",
        f"Размеры выборок: {ctx.sample_sizes}",
        f"Распределение: {ctx.distribution.value}",
        f"Дисперсии: {ctx.variance.value}",
        f"Выбранный тест: {result['test_name']}",
        f"Статистика теста: {result['statistic']}",
        f"p-value: {result['p_value']}",
        f"alpha: {result['alpha']}",
        f"Решение: {'H0 отвергается' if result['reject_h0'] else 'H0 не отвергается'}",
    ]

    if result.get("posthoc") is not None:
        lines.append(f"Post-hoc: {result['posthoc']['method']}")
        lines.append(f"Post-hoc result: {result['posthoc']['results']}")

    warnings = result.get("warnings", [])
    if warnings:
        lines.append("\n Предупреждения: ")
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines)


def _get_validator(ctx: ABContext):
    """
    Возвращает валидатор по типу данных.
    """
    if ctx.data_type == DataType.QUANTITATIVE:
        return QuantitativeValidator()

    if ctx.data_type == DataType.CATEGORICAL:
        return CategoricalValidator()

    raise ValueError(f"Unsupported data type: {ctx.data_type}")


def _normalize_result(raw_result) -> TestResult:

    if hasattr(raw_result, "statistic") and hasattr(raw_result, "pvalue"):
        return TestResult(
            statistic=raw_result.statistic,
            pvalue=raw_result.pvalue
        )

    if isinstance(raw_result, tuple) and len(raw_result) >= 2:
        return TestResult(
            statistic=raw_result[0],
            pvalue=raw_result[1]
        )

    return TestResult(statistic=None, pvalue=None)


def run_ab_test(
    ctx: ABContext,
    *samples: np.ndarray,
    alpha: float = 0.05,
    visualize: bool = False
) -> Dict[str, Any]:
    """
    Основной исполнитель A/B теста.
    """

    # ---------- 1. Базовая валидация ----------
    if len(samples) != ctx.groups:
        raise ValueError(
            f"Expected {ctx.groups} groups, got {len(samples)}"
        )

    clean_samples = []
    for i, s in enumerate(samples):
        s = np.asarray(s)

        if s.ndim != 1:
            raise ValueError(f"Sample {i} is not one-dimensional")

        if ctx.data_type == DataType.QUANTITATIVE:
            s = s[~np.isnan(s)]

        clean_samples.append(s)

    # ---------- 2. Типо-зависимая валидация ----------
    validator = _get_validator(ctx)
    try:
        validator.validate(clean_samples)
    except ValidationError as e:
        raise ValidationError(f"Input validation failed: {e}")

    # ---------- 3. Размеры выборок ----------
    ctx.sample_sizes = [len(s) for s in clean_samples]

    # ---------- 4. Визуализация ----------
    if visualize:
        if ctx.data_type == DataType.QUANTITATIVE:
            plot_quantitative(clean_samples)
        elif ctx.data_type == DataType.CATEGORICAL:
            plot_categorical(clean_samples)

    # ---------- 5. Диагностика ----------
    if ctx.forced_test is None:
        ctx = run_diagnostics(ctx, *clean_samples, alpha=alpha)

    # ---------- 6. Выбор теста ----------
    test_fn = select_test(ctx)
    ctx.test_name = test_fn.__name__

    # ---------- 7. Проверка поддержки alternative ----------
    warnings = []
    alt_str = _get_alternative(ctx)

    if alt_str != "two-sided" and ctx.test_name in TEST_WITHOUT_ALTERNATIVE:
        warnings.append(
            f"Тест {ctx.test_name} не поддерживает одностороннюю альтернативную гипотезу"
            f"Фактически был выполнен двусторонний тест."
        )

    # ---------- 8. Запуск теста ----------
    raw_result = test_fn(*clean_samples)
    result = _normalize_result(raw_result)

    p_value = getattr(result, "pvalue", None)
    reject_h0 = p_value is not None and p_value < alpha

    # ---------- 9. Post-hoc ----------
    posthoc_result = None

    if reject_h0 and ctx.groups > 2 and ctx.posthoc == Posthoc.YES:
        try:
            posthoc_result = run_posthoc(ctx, clean_samples, alpha=alpha)
        except Exception as e:
            posthoc_result = {
                "method": "error",
                "error": str(e)
            }

    # ---------- 10. Унификация результата ----------
    output = {
        "test_name": test_fn.__name__,
        "statistic": getattr(result, "statistic", None),
        "p_value": getattr(result, "pvalue", None),
        "alpha": alpha,
        "reject_h0": getattr(result, "pvalue", 1.0) < alpha,
        "context": ctx,
        "posthoc": posthoc_result,
        "warnings": warnings
    }

    output["summary"] = build_summary(output)

    return output
