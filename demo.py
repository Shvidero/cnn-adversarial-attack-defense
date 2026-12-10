import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from config import (
    DATA_DIR, CLASSES,
    BASELINE_MODEL_PATH, PROTECTED_MODEL_PATH
)
from model import CNN
from attack import fgsm_attack


def load_model(path):
    """Загрузка обученной модели на процессор."""
    model = CNN()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def predict(model, image):
    """Определение класса изображения."""
    with torch.no_grad():
        return model(image).argmax(dim=1).item()


def show_result(ax, image, title, predicted, actual):
    """Отображение изображения и результата классификации."""
    ax.imshow(image[0].cpu().permute(1, 2, 0).numpy(),
              interpolation="nearest")

    color = "green" if predicted == actual else "red"

    ax.set_title(f"{title}\n{CLASSES[predicted]}", color=color)
    ax.axis("off")


def main():
    baseline = load_model(BASELINE_MODEL_PATH)
    protected = load_model(PROTECTED_MODEL_PATH)

    dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

    print("Демонстрация атаки FGSM и защиты")
    print("Количество изображений:", len(dataset))

    while True:
        value = input("\nНомер изображения (0–9999) или q для выхода: ")

        if value.lower() == "q":
            break

        if not value.isdigit() or int(value) >= len(dataset):
            print("Некорректный номер изображения")
            continue

        index = int(value)

        value = input("Интенсивность атаки (0–16): ")

        if not value.isdigit() or int(value) > 16:
            print("Некорректная интенсивность")
            continue

        epsilon = int(value) / 255

        image, label = dataset[index]
        image = image.unsqueeze(0)
        labels = torch.tensor([label])

        # Атакуем каждую модель с учётом её весов
        adv_baseline = fgsm_attack(
            baseline, image, labels, epsilon
        )

        adv_protected = fgsm_attack(
            protected, image, labels, epsilon
        )

        baseline_clean = predict(baseline, image)
        baseline_adv = predict(baseline, adv_baseline)

        protected_clean = predict(protected, image)
        protected_adv = predict(protected, adv_protected)

        print("\nИстинный класс:", CLASSES[label])
        print("Без защиты до атаки:", CLASSES[baseline_clean])
        print("Без защиты после атаки:", CLASSES[baseline_adv])
        print("С защитой до атаки:", CLASSES[protected_clean])
        print("С защитой после атаки:", CLASSES[protected_adv])

        fig, axes = plt.subplots(2, 2, figsize=(7, 7))

        show_result(
            axes[0, 0], image,
            "Без защиты — оригинал", baseline_clean, label
        )

        show_result(
            axes[0, 1], adv_baseline,
            "Без защиты — атака", baseline_adv, label
        )

        show_result(
            axes[1, 0], image,
            "С защитой — оригинал", protected_clean, label
        )

        show_result(
            axes[1, 1], adv_protected,
            "С защитой — атака", protected_adv, label
        )

        fig.suptitle(
            f"Истинный класс: {CLASSES[label]}\n"
            f"Интенсивность атаки: {round(epsilon * 255)}/255"
        )

        plt.tight_layout()
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()