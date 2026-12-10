from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# Параметры обучения модели
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
NUM_CLASSES = 10
VAL_RATIO = 0.1

# Интенсивность атаки FGSM
EPSILONS = [0, 1/255, 2/255, 4/255, 8/255, 16/255]

# Параметры дополнительного обучения для защиты
DEFENSE_EPOCHS = 5
DEFENSE_EPSILON = 8/255

# Параметры контрольной модели
CONTROL_EPOCHS = DEFENSE_EPOCHS

ALPHA = 0.05  # уровень статистической значимости

BASELINE_MODEL_PATH = MODELS_DIR / "baseline.pth"
PROTECTED_MODEL_PATH = MODELS_DIR / "protected.pth"
CONTROL_MODEL_PATH = MODELS_DIR / "control.pth"

CLASSES = (
    "Самолёт", "Автомобиль", "Птица", "Кошка",
    "Олень", "Собака", "Лягушка", "Лошадь",
    "Корабль", "Грузовик"
)