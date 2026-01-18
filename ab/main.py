import numpy as np

from ab.context_builder import build_context_from_user
from ab.executor import run_ab_test


if __name__ == "__main__":
    # Количественные данные
    a = np.random.normal(25, 5, 4000)
    b = np.random.normal(25, 5, 4000)
    c = np.random.normal(50, 5, 4000)

    # 1. Пользователь собирает контекст
    ctx = build_context_from_user()

    # 2. Запуск A/B теста
    result = run_ab_test(ctx, a, b, c, alpha=0.05, visualize=True)

    # 3. Вывод результата
    print("\n=== Результат A/B теста ===")
    print(result["summary"])

    # Категориальные данные
    # a = np.random.binomial(1, 0.4, 4000)
    # b = np.random.binomial(1, 0.55, 4000)
    # c = np.random.binomial(1, 0.75, 4000)
    #
    # ctx = build_context_from_user()
    #
    # result = run_ab_test(ctx, a, b, c, visualize=True)
    #
    # print("\n=== Результат A/B теста ===")
    # print(result["summary"])
