from enum import Enum
from dataclasses import dataclass
from typing import Optional, Callable, Sequence


class DataType(Enum):
    """Тип данных"""
    QUANTITATIVE = "quantitative"
    CATEGORICAL = "categorical"


class Dependency(Enum):
    """Зависимость выборок"""
    INDEPENDENT = "independent"
    DEPENDENT = "dependent"


class Distribution(Enum):
    """Тип распределения"""
    NORMAL = "normal"
    NON_NORMAL = "non_normal"
    UNKNOWN = "unknown"


class Variance(Enum):
    """Равенство дисперсий"""
    EQUAL = "equal"
    UNEQUAL = "unequal"
    UNKNOWN = "unknown"


class Alternative(Enum):
    """Альтернативная гипотеза"""
    TWO_SIDED = "two-sided"
    LESS = "less"
    GREATER = "greater"


class Posthoc(Enum):
    """Множественное тестирование"""
    YES = "yes"
    NO = "no"


@dataclass
class ABContext:
    """Контекст статистического эксперимента (A/B теста)"""

    # Тип данных
    data_type: DataType

    # Зависимость выборок
    dependency: Dependency

    # Количество групп
    groups: int

    # Размер выборок
    sample_sizes: Optional[Sequence[int]] = None

    # Диагностируемые характеристики
    distribution: Distribution = Distribution.UNKNOWN
    variance: Variance = Variance.UNKNOWN

    # Альтернативная гипотеза
    alternative: Alternative = Alternative.TWO_SIDED

    # Posthoc
    posthoc: Posthoc = Posthoc.YES

    # Ручной выбор статистического критерия (опционально)
    forced_test: Optional[Callable] = None
