# Central configuration.
from pathlib import Path
import torch

DRIVE_ROOT  = Path("/content/drive/MyDrive/retinal_project")
DATA_DIR    = Path("aptos")
CACHE_DIR   = DATA_DIR / "train_images_224"
RESULTS_DIR = DRIVE_ROOT / "results"

NUM_CLASSES = 5
IMG_SIZE    = 224
FRACTIONS   = [0.01, 0.05, 0.10, 0.20, 1.00]
SEEDS       = [0, 1, 2]
EPOCHS      = 8
BATCH_SIZE  = 32
LR          = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

device = "cuda" if torch.cuda.is_available() else "cpu"
