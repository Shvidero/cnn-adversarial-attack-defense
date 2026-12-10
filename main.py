import json
import torch

from config import CONTROL_MODEL_PATH
from control import train_control

from config import (
    DEVICE, RESULTS_DIR, BASELINE_MODEL_PATH, EPSILONS
)
from dataset import get_dataloaders
from model import CNN
from train import set_seed, train_model, evaluate
from attack import evaluate_attack

from copy import deepcopy
from config import PROTECTED_MODEL_PATH
from defense import train_defense

from evaluation import statistical_analysis

from visualization import plot_results


def main():
    set_seed()

    print("Устройство:", DEVICE)

    train_loader, val_loader, test_loader = get_dataloaders()
    model = CNN().to(DEVICE)

    RESULTS_DIR.mkdir(exist_ok=True)

    if BASELINE_MODEL_PATH.exists():
        print("Загрузка обученной модели")
        model.load_state_dict(
            torch.load(
                BASELINE_MODEL_PATH,
                map_location=DEVICE,
                weights_only=True
            )
        )
    else:
        print("Обучение исходной модели")
        history = train_model(model, train_loader, val_loader)
        history["test_accuracy"] = evaluate(model, test_loader)

        with open(RESULTS_DIR / "training_history.json", "w",
                  encoding="utf-8") as file:
            json.dump(history, file, indent=4)

    accuracy = evaluate(model, test_loader)
    print(f"Исходная точность: {accuracy:.2%}")

    print("\nАтака FGSM")
    attack_results = []

    for epsilon in EPSILONS:
        accuracy, distortion, predictions = evaluate_attack(
            model, test_loader, epsilon
        )

        attack_results.append({
            "epsilon": epsilon,
            "accuracy": accuracy,
            "mean_distortion": distortion,
            "correct_predictions": predictions
        })

        print(
            f"Epsilon: {epsilon:.4f} | "
            f"Точность: {accuracy:.2%} | "
            f"Искажение: {distortion:.4f}"
        )

    with open(RESULTS_DIR / "attack_results.json", "w",
              encoding="utf-8") as file:
        json.dump(attack_results, file, indent=4)

    # Защита исходной модели
    protected_model = deepcopy(model)

    if PROTECTED_MODEL_PATH.exists():
        print("\nЗагрузка защищённой модели")
        protected_model.load_state_dict(
            torch.load(
                PROTECTED_MODEL_PATH,
                map_location=DEVICE,
                weights_only=True
            )
        )
    else:
        print("\nДообучение модели для защиты")
        history = train_defense(
            protected_model, train_loader, val_loader
        )

        with open(RESULTS_DIR / "defense_history.json", "w",
                  encoding="utf-8") as file:
            json.dump(history, file, indent=4)

    accuracy = evaluate(protected_model, test_loader)
    print(f"\nТочность защищённой модели: {accuracy:.2%}")

    # Повторная атака с учётом новых весов
    print("\nАтака на защищённую модель")
    defense_results = []

    for epsilon in EPSILONS:
        accuracy, distortion, predictions = evaluate_attack(
            protected_model, test_loader, epsilon
        )

        defense_results.append({
            "epsilon": epsilon,
            "accuracy": accuracy,
            "mean_distortion": distortion,
            "correct_predictions": predictions
        })

        print(
            f"Epsilon: {epsilon:.4f} | "
            f"Точность: {accuracy:.2%} | "
            f"Искажение: {distortion:.4f}"
        )

    with open(RESULTS_DIR / "defense_results.json", "w",
              encoding="utf-8") as file:
        json.dump(defense_results, file, indent=4)
    
    # Обучение контрольной модели
    control_model = deepcopy(model)

    if CONTROL_MODEL_PATH.exists():
        print("\nЗагрузка контрольной модели")
        control_model.load_state_dict(
            torch.load(
                CONTROL_MODEL_PATH,
                map_location=DEVICE,
                weights_only=True
            )
        )
    else:
        print("\nДополнительное обучение контрольной модели")

        set_seed()
        control_loader, control_val_loader, _ = get_dataloaders()

        history = train_control(
            control_model, control_loader, control_val_loader
        )

        with open(RESULTS_DIR / "control_history.json", "w",
                  encoding="utf-8") as file:
            json.dump(history, file, indent=4)

    accuracy = evaluate(control_model, test_loader)
    print(f"\nТочность контрольной модели: {accuracy:.2%}")

    print("\nАтака на контрольную модель")
    control_results = []

    for epsilon in EPSILONS:
        accuracy, distortion, predictions = evaluate_attack(
            control_model, test_loader, epsilon
        )

        control_results.append({
            "epsilon": epsilon,
            "accuracy": accuracy,
            "mean_distortion": distortion,
            "correct_predictions": predictions
        })

        print(
            f"Epsilon: {epsilon:.4f} | "
            f"Точность: {accuracy:.2%} | "
            f"Искажение: {distortion:.4f}"
        )

    with open(RESULTS_DIR / "control_results.json", "w",
              encoding="utf-8") as file:
        json.dump(control_results, file, indent=4)

    # Статистический анализ
    print("\nСтатистический анализ")

    statistics = statistical_analysis(
        attack_results, defense_results, control_results
    )

    with open(RESULTS_DIR / "statistics.json", "w",
              encoding="utf-8") as file:
        json.dump(statistics, file, indent=4)

    # Построение графиков
    print("\nПостроение графиков")

    plot_results(model, protected_model, test_loader)

    print("Результаты сохранены в папке results")


if __name__ == "__main__":
    main()