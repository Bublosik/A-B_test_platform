from abc import ABC, abstractmethod
from typing import Sequence
import numpy as np


class ValidationError(ValueError):
    """Ошибка валидации входных данных."""
    pass


class BaseValidator(ABC):
    """
    Базовый интерфейс для валидаторов данных.
    """

    @abstractmethod
    def validate(self, samples: Sequence[np.ndarray]) -> None:
        """
        Проверяет корректность входных данных.

        Должен:
        - ничего не возвращать при успехе
        - выбрасывать ValidationError при ошибке
        """
        pass
