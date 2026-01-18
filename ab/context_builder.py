from ab.context import ABContext, DataType, Dependency, Alternative, Posthoc
from scipy import stats


def build_context_from_user() -> ABContext:
    """
    Пошагово собирает ABContext через вопросы пользователю.
    """
    print("\n=== Настройка статистического эксперимента ===\n")

    manual = _ask_manual_mode()
    alternative = _ask_alternative()
    posthoc = _ask_posthoc()

    if manual:
        test_fn = _select_manual_test()
        return ABContext(
            data_type=DataType.QUANTITATIVE,
            dependency=Dependency.INDEPENDENT,
            groups=2,
            forced_test=test_fn,
            alternative=alternative,
            posthoc=posthoc
        )

    data_type = _ask_data_type()
    dependency = _ask_dependency()
    groups = _ask_groups()

    return ABContext(
        data_type=data_type,
        dependency=dependency,
        groups=groups,
        alternative=alternative,
        posthoc=posthoc
    )


# ---------------------------------------------------------------------
# Вопросы пользователю
# ---------------------------------------------------------------------

def _ask_manual_mode() -> bool:
    while True:
        print("Вы хотите выбрать тест вручную?")
        print("1 — Да")
        print("2 — Нет (автоматический выбор)")

        choice = input("Выберите (1/2): ").strip()

        if choice == "1":
            return True
        if choice == "2":
            return False

        print("❌ Неверный ввод\n")


def _ask_data_type() -> DataType:
    while True:
        print("\nТип данных:")
        print("1 — Количественные")
        print("2 — Категориальные")

        choice = input("Выберите (1/2): ").strip()

        if choice == "1":
            return DataType.QUANTITATIVE
        if choice == "2":
            return DataType.CATEGORICAL

        print("❌ Неверный ввод\n")


def _ask_dependency() -> Dependency:
    while True:
        print("\nЗависимость выборок:")
        print("1 — Независимые")
        print("2 — Зависимые (парные)")

        choice = input("Выберите (1/2): ").strip()

        if choice == "1":
            return Dependency.INDEPENDENT
        if choice == "2":
            return Dependency.DEPENDENT

        print("❌ Неверный ввод\n")


def _ask_groups() -> int:
    while True:
        value = input("\nВведите количество групп (целое число ≥ 2): ").strip()

        if value.isdigit() and int(value) >= 2:
            return int(value)

        print("❌ Нужно целое число ≥ 2\n")


def _select_manual_test() -> callable:
    print("\nВыберите статистический тест:")

    tests = {
        "1": ("t-test (independent)", stats.ttest_ind),
        "2": ("Welch t-test", lambda a, b: stats.ttest_ind(a, b, equal_var=False)),
        "3": ("Mann–Whitney U", stats.mannwhitneyu),
        "4": ("Wilcoxon", stats.wilcoxon),
        "5": ("Kruskal–Wallis", stats.kruskal),
    }

    for key, (name, _) in tests.items():
        print(f"{key} — {name}")

    while True:
        choice = input("Введите номер теста: ").strip()

        if choice in tests:
            fn = tests[choice][1]
            fn.__name__ = tests[choice][0]
            return fn

        print("❌ Неверный выбор\n")


def _ask_alternative() -> Alternative:
    print("\nВыберите тип альтернативной гипотезы:")
    print("1 — Двусторонняя (A ≠ B)")
    print("2 — A < B")
    print("3 — A > B")

    choice = input("Выберите (1/2/3): ").strip()

    if choice == "1":
        return Alternative.TWO_SIDED
    if choice == "2":
        return Alternative.LESS
    if choice == "3":
        return Alternative.GREATER

    return Alternative.TWO_SIDED


def _ask_posthoc() -> Posthoc:
    print("\nПроводить множественное сравнение при возможности и отклонение H0?")
    print("1 — Да")
    print("2 — Нет")

    choice = input("Выберите (1/2): ").strip()

    if choice == "1":
        return Posthoc.YES
    if choice == "2":
        return Posthoc.NO

    return Posthoc.YES
