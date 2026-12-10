import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from config import DATA_DIR, BATCH_SIZE, SEED, VAL_RATIO


def get_dataloaders():
    """Загрузка CIFAR-10 и разделение данных на выборки."""

    # Переводим изображения в тензоры со значениями от 0 до 1
    transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    # Выделяем 10% обучающих данных для валидации
    val_size = int(len(train_dataset) * VAL_RATIO)
    train_size = len(train_dataset) - val_size

    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader