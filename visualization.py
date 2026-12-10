import json
import matplotlib.pyplot as plt

from config import RESULTS_DIR
import torch

from config import DEVICE, CLASSES, EPSILONS
from attack import fgsm_attack


def load_results(filename):
    """Чтение сохранённых результатов эксперимента."""
    with open(RESULTS_DIR / filename, encoding="utf-8") as file:
        return json.load(file)


def save_plot(filename):
    """Сохранение графика."""
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()


def plot_training():
    """Графики обучения исходной модели."""

    if not (RESULTS_DIR / "training_history.json").exists():
        return
    
    history = load_results("training_history.json")
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [acc * 100 for acc in history["train_accuracy"]],
            marker="o", label="Обучение")
    plt.plot(epochs, [acc * 100 for acc in history["val_accuracy"]],
            marker="o", label="Валидация")
    plt.xlabel("Эпоха")
    plt.ylabel("Точность, %")
    plt.title("Точность классификации при обучении")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("training_accuracy.png")

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], marker="o")
    plt.xlabel("Эпоха")
    plt.ylabel("Функция потерь")
    plt.title("Изменение функции потерь при обучении")
    plt.xticks(epochs)
    plt.grid(alpha=0.3)
    save_plot("training_loss.png")


def plot_attack():
    """Сравнение устойчивости моделей и оценка искажений."""
    baseline = load_results("attack_results.json")
    protected = load_results("defense_results.json")
    control = load_results("control_results.json")

    eps = [round(item["epsilon"] * 255) for item in baseline]

    plt.figure(figsize=(8, 5))

    plt.plot(
        eps,
        [item["accuracy"] * 100 for item in baseline],
        marker="o", label="Исходная модель"
    )
    plt.plot(
        eps,
        [item["accuracy"] * 100 for item in protected],
        marker="o", label="Защищённая модель"
    )
    plt.plot(
        eps,
        [item["accuracy"] * 100 for item in control],
        marker="s", label="Контрольная модель"
    )

    plt.xlabel("Интенсивность атаки (epsilon × 255)")
    plt.ylabel("Точность, %")
    plt.title("Устойчивость моделей к атаке FGSM")
    plt.xticks(eps)
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("attack_accuracy.png")

    plt.figure(figsize=(8, 5))

    for results, name in [
        (baseline, "Исходная модель"),
        (protected, "Защищённая модель"),
        (control, "Контрольная модель")
    ]:
        plt.plot(
            eps,
            [item["mean_distortion"] * 255 for item in results],
            marker="o", label=name
        )

    plt.xlabel("Интенсивность атаки (epsilon × 255)")
    plt.ylabel("Среднее изменение канала (шкала 0–255)")
    plt.title("Величина искажения изображений")
    plt.xticks(eps)
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("distortion.png")


def plot_defense():
    """Сравнение результатов дополнительного обучения."""
    
    if not (RESULTS_DIR / "defense_history.json").exists():
        return

    if not (RESULTS_DIR / "control_history.json").exists():
        return

    protected = load_results("defense_history.json")
    control = load_results("control_history.json")

    epochs = range(1, len(protected["loss"]) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        [acc * 100 for acc in protected["val_accuracy"]],
        marker="o", label="Защищённая модель"
    )
    plt.plot(
        epochs,
        [acc * 100 for acc in control["val_accuracy"]],
        marker="s", label="Контрольная модель"
    )

    plt.xlabel("Эпоха")
    plt.ylabel("Точность, %")
    plt.title("Точность на валидации при дообучении")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("defense_training.png")


def plot_examples(model, test_loader, filename):
    """Примеры изображений при разных интенсивностях атаки."""
    model.eval()

    images, labels = next(iter(test_loader))
    images = images[:5].to(DEVICE)
    labels = labels[:5].to(DEVICE)

    fig, axes = plt.subplots(
        len(images), len(EPSILONS),
        figsize=(14, 11)
    )

    for col, epsilon in enumerate(EPSILONS):
        adv_images = fgsm_attack(
            model, images, labels, epsilon
        )

        with torch.no_grad():
            predictions = model(adv_images).argmax(dim=1)

        for row in range(len(images)):
            ax = axes[row, col]

            image = adv_images[row].cpu().permute(1, 2, 0)
            ax.imshow(image.numpy(), interpolation="nearest")

            predicted = predictions[row].item()
            actual = labels[row].item()

            color = "green" if predicted == actual else "red"

            ax.set_title(CLASSES[predicted], color=color)
            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                title = (
                    "Оригинал" if epsilon == 0
                    else f"ε = {round(epsilon * 255)}/255"
                )

                ax.set_title(
                    f"{title}\n{CLASSES[predicted]}",
                    color=color
                )

            if col == 0:
                ax.set_ylabel(
                    f"Класс:\n{CLASSES[actual]}"
                )

    if filename == "baseline_examples.png":
        fig.suptitle("Атака FGSM на модель без защиты")
    else:
        fig.suptitle("Атака FGSM на модель с защитой")
    save_plot(filename)


def plot_results(model, protected_model, test_loader):
    """Построение графиков и визуализация результатов атаки."""
    plot_training()
    plot_attack()
    plot_defense()

    plot_examples(model, test_loader, "baseline_examples.png")
    plot_examples(protected_model, test_loader, "protected_examples.png")