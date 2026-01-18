import numpy as np
import warnings
from ab.validators.base import BaseValidator, ValidationError


class QuantitativeValidator(BaseValidator):

    def validate(self, samples):
        for i, s in enumerate(samples):

            if len(s) < 2:
                raise ValidationError(
                    f"Sample {i} must contain at least 2 observations"
                )

            if not np.issubdtype(s.dtype, np.number):
                raise ValidationError(
                    f"Sample {i} contains non-numeric values"
                )

            # Проверка нулевой дисперсии
            if np.all(s == s[0]):
                raise ValidationError(
                    f"Sample {i} has zero variance"
                )

            # --- Warning: бинарные данные ---
            unique_values = np.unique(s)

            if set(unique_values).issubset({0, 1}):
                warnings.warn(
                    "Binary data detected (0/1). "
                    "You are treating conversion data as QUANTITATIVE. "
                    "Welch/t-test uses a normal approximation. "
                    "For exact inference, CATEGORICAL tests "
                    "chi2 or Fisher exact are recommended.",
                    UserWarning
                )
