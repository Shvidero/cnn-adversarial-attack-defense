import time

import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    DEVICE, SEED, EPOCHS, LEARNING_RATE,
    MODELS_DIR, BASELINE_MODEL_PATH
)


def set_seed():
    """Фиксация случайных состояний для воспроизводимости."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader):
    """Расчёт точности классификации."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train_model(model, train_loader, val_loader):
    """Обучение модели и сохранение лучших весов."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    history = {
        "loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_accuracy = -1
    MODELS_DIR.mkdir(exist_ok=True)

    # Начало измерения вычислительных ресурсов
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        initial_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()


    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in tqdm(
            train_loader, desc=f"Эпоха {epoch + 1}/{EPOCHS}"
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Прямой проход и расчёт ошибки
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Обратное распространение ошибки
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = correct / total
        val_accuracy = evaluate(model, val_loader)

        history["loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(f"Ошибка: {train_loss:.4f}")
        print(f"Точность обучения: {train_accuracy:.2%}")
        print(f"Точность валидации: {val_accuracy:.2%}")

        # Сохраняем модель с лучшей точностью на валидации
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), BASELINE_MODEL_PATH)

    model.load_state_dict(
        torch.load(BASELINE_MODEL_PATH, map_location=DEVICE,
                   weights_only=True)
    )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        history["peak_memory_mb"] = (
            torch.cuda.max_memory_allocated() - initial_memory
        ) / 1024**2

    history["training_time"] = time.perf_counter() - start

    print(f"Время обучения: {history['training_time']:.2f} сек.")

    if "peak_memory_mb" in history:
        print(
            f"Пиковая видеопамять: "
            f"{history['peak_memory_mb']:.2f} МиБ"
        )
        
    return history