import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from config import ALPHA


def compare_predictions(first, second):
    """Сравнение правильности предсказаний критерием Мак-Немара."""
    first = np.array(first, dtype=bool)
    second = np.array(second, dtype=bool)

    a = int(np.sum(first & second))
    b = int(np.sum(first & ~second))
    c = int(np.sum(~first & second))
    d = int(np.sum(~first & ~second))

    table = [[a, b], [c, d]]

    result = mcnemar(table, exact=True)

    return {
        "table": table,
        "accuracy_difference": float(second.mean() - first.mean()),
        "p_value": float(result.pvalue)
    }


def statistical_analysis(attack_results, defense_results, control_results):
    """Статистическое сравнение трёх моделей."""
    results = []

    baseline_clean = attack_results[0]["correct_predictions"]
    protected_clean = defense_results[0]["correct_predictions"]
    control_clean = control_results[0]["correct_predictions"]

    for attack, defense, control in zip(
        attack_results, defense_results, control_results
    ):
        epsilon = attack["epsilon"]

        if epsilon == 0:
            continue

        comparisons = [
            (
                "Влияние атаки на исходную модель",
                baseline_clean,
                attack["correct_predictions"]
            ),
            (
                "Влияние атаки на защищённую модель",
                protected_clean,
                defense["correct_predictions"]
            ),
            (
                "Влияние атаки на контрольную модель",
                control_clean,
                control["correct_predictions"]
            ),
            (
                "Эффективность защиты",
                attack["correct_predictions"],
                defense["correct_predictions"]
            ),
            (
                "Влияние обычного дообучения",
                attack["correct_predictions"],
                control["correct_predictions"]
            ),
            (
                "Защищённая модель против контрольной",
                control["correct_predictions"],
                defense["correct_predictions"]
            )
        ]

        for name, first, second in comparisons:
            result = compare_predictions(first, second)
            result["experiment"] = name
            result["epsilon"] = epsilon

            results.append(result)

    # Поправка Холма для множественных сравнений
    p_values = [result["p_value"] for result in results]

    _, corrected, _, _ = multipletests(
        p_values, alpha=ALPHA, method="holm"
    )

    for result, p_value in zip(results, corrected):
        result["corrected_p_value"] = float(p_value)
        result["p_value_underflow"] = bool(p_value == 0)
        result["significant"] = bool(p_value < ALPHA)

        p_text = f"{p_value:.4e}" if p_value > 0 else "< 1e-300"

        print(
            f"{result['experiment']} | "
            f"Epsilon: {result['epsilon']:.4f} | "
            f"Разница: {result['accuracy_difference'] * 100:+.2f} п.п. | "
            f"p-value: {p_text} | "
            f"Значимо: {'да' if result['significant'] else 'нет'}"
        )

    return results