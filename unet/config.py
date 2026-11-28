from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "unet" / "runs" / "baseline"
IMAGE_SIZE = 256
SEED = 42
LEARNING_RATE = 3e-4
BATCH_SIZE = 8
EPOCHS = 50
