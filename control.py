import time
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    DEVICE, CONTROL_EPOCHS, LEARNING_RATE,
    CONTROL_MODEL_PATH
)
from train import evaluate


def train_control(model, train_loader, val_loader):
    """Дополнительное обучение модели на чистых изображениях."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    history = {
        "loss": [],
        "val_accuracy": []
    }

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        initial_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for epoch in range(CONTROL_EPOCHS):
        model.train()
        total_loss = 0
        total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Контроль: эпоха {epoch + 1}/{CONTROL_EPOCHS}"
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Сохраняем такой же размер батча, как при защите
            images = torch.cat((images, images), dim=0)
            labels = torch.cat((labels, labels), dim=0)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        train_loss = total_loss / total
        val_accuracy = evaluate(model, val_loader)

        history["loss"].append(train_loss)
        history["val_accuracy"].append(val_accuracy)

        print(f"Ошибка: {train_loss:.4f}")
        print(f"Точность валидации: {val_accuracy:.2%}")

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        history["peak_memory_mb"] = (
            torch.cuda.max_memory_allocated() - initial_memory
        ) / 1024**2

    history["training_time"] = time.perf_counter() - start

    torch.save(model.state_dict(), CONTROL_MODEL_PATH)

    print(f"Время обучения: {history['training_time']:.2f} сек.")

    return history