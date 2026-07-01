from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_NAME = "rifkiaputri/idk-mrc"

MODEL_NAME = "rifkiaputri/indobert-base-id-finetune-idk-mrc"
BASE_MODEL_NAME = "indolem/indobert-base-uncased"

TRAIN_PARAMS = {
    "learning_rate": 3e-5,
    "batch_size": 16,
    "num_epochs": 3,
    "weight_decay": 0.01,
    "max_length": 384,
    "doc_stride": 128,
}

EVAL_PARAMS = {
    "batch_size": 16,
    "max_length": 384,
    "doc_stride": 128,
}
