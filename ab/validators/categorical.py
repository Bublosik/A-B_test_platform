import numpy as np
from ab.validators.base import BaseValidator, ValidationError


class CategoricalValidator(BaseValidator):

    def validate(self, samples):

        encoded_samples = []
        categories = None

        for i, s in enumerate(samples):

            s = np.asarray(s)

            encoded = self._encode_binary(s)

            if categories is None:
                categories = set(encoded)
            else:
                if set(encoded) != categories:
                    raise ValidationError(
                        "All categorical samples must share the same categories"
                    )

            encoded_samples.append(encoded)

        samples[:] = encoded_samples

    def _encode_binary(self, s: np.ndarray) -> np.ndarray:
        unique = set(np.unique(s))

        mapping = {
            0: 0, 1: 1,
            False: 0, True: 1,
            "no": 0, "yes": 1,
            "NO": 0, "YES": 1
        }

        try:
            encoded = np.array([
                mapping[str(x).lower() if isinstance(x, str) else x]
                for x in s
            ])
        except KeyError:
            raise ValidationError(
                f"Unsupported categorical values: {unique}"
            )

        if set(encoded) != {0, 1}:
            raise ValidationError(
                f"Categorical sample must be binary, got {unique}"
            )

        return encoded
