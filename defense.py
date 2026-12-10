import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    DEVICE, DEFENSE_EPOCHS, DEFENSE_EPSILON,
    LEARNING_RATE, PROTECTED_MODEL_PATH
)
from attack import fgsm_attack
from train import evaluate


def train_defense(model, train_loader, val_loader):
    """Дообучение модели на чистых и враждебных изображениях."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    history = {
        "loss": [],
        "val_accuracy": []
    }

    for epoch in range(DEFENSE_EPOCHS):
        total_loss = 0
        total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Защита: эпоха {epoch + 1}/{DEFENSE_EPOCHS}"
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Генерируем атаку с текущими весами модели
            model.eval()
            adv_images = fgsm_attack(
                model, images, labels, DEFENSE_EPSILON
            )

            # Объединяем чистые и атакованные изображения
            mixed_images = torch.cat((images, adv_images), dim=0)
            mixed_labels = torch.cat((labels, labels), dim=0)

            model.train()
            optimizer.zero_grad()

            outputs = model(mixed_images)
            loss = criterion(outputs, mixed_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * mixed_labels.size(0)
            total += mixed_labels.size(0)

        train_loss = total_loss / total
        val_accuracy = evaluate(model, val_loader)

        history["loss"].append(train_loss)
        history["val_accuracy"].append(val_accuracy)

        print(f"Ошибка: {train_loss:.4f}")
        print(f"Точность валидации: {val_accuracy:.2%}")

    torch.save(model.state_dict(), PROTECTED_MODEL_PATH)

    return history