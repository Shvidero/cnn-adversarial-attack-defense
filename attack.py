import torch
import torch.nn as nn

from config import DEVICE


def fgsm_attack(model, images, labels, epsilon):
    """Создание враждебных изображений методом FGSM."""
    images = images.detach().clone()
    images.requires_grad_(True)

    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)

    gradient = torch.autograd.grad(loss, images)[0]

    # Изменяем пиксели в направлении увеличения ошибки
    adv_images = images + epsilon * gradient.sign()

    # Ограничиваем допустимые значения яркости
    adv_images = torch.clamp(adv_images, 0, 1)

    return adv_images.detach()


def evaluate_attack(model, loader, epsilon):
    """Оценка точности модели и величины искажений после атаки."""
    model.eval()

    correct = 0
    total = 0
    total_distortion = 0
    correct_predictions = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        adv_images = fgsm_attack(model, images, labels, epsilon)

        with torch.no_grad():
            predictions = model(adv_images).argmax(dim=1)

        matches = predictions == labels

        correct += matches.sum().item()
        total += labels.size(0)

        correct_predictions.extend(matches.cpu().tolist())

        total_distortion += (
            (adv_images - images).abs().sum().item()
        )

    mean_distortion = total_distortion / (total * 3 * 32 * 32)

    return correct / total, mean_distortion, correct_predictions