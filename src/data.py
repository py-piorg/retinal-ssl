# Data: dataset, transforms, caching, splits, subsampling.
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from config import (NUM_CLASSES, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                    DATA_DIR, CACHE_DIR, BATCH_SIZE)

train_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class APTOSDataset(Dataset):
    def __init__(self, frame, img_dir, tf):
        self.frame = frame.reset_index(drop=True)
        self.img_dir = str(img_dir)
        self.tf = tf
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["id_code"] + ".png")).convert("RGB")
        return self.tf(img), int(row["diagnosis"])

def build_cache(df, src_dir, cache_dir, size=IMG_SIZE):
    # One-time: resize every image to `size` and save, so epochs are fast.
    os.makedirs(str(cache_dir), exist_ok=True)
    for code in df["id_code"]:
        dst = os.path.join(str(cache_dir), code + ".png")
        if os.path.exists(dst):
            continue
        src = os.path.join(str(src_dir), code + ".png")
        Image.open(src).convert("RGB").resize((size, size)).save(dst)

def load_splits(data_dir=DATA_DIR, seed=42):
    df = pd.read_csv(os.path.join(str(data_dir), "train.csv"))
    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["diagnosis"], random_state=seed)
    return df, train_df, val_df

def stratified_subsample(frame, fraction, seed):
    if fraction >= 1.0:
        return frame
    parts = [g.sample(max(1, round(len(g) * fraction)), random_state=seed)
             for _, g in frame.groupby("diagnosis")]
    return pd.concat(parts).reset_index(drop=True)

def loader(frame, img_dir, tf, batch_size=BATCH_SIZE, shuffle=False):
    return DataLoader(APTOSDataset(frame, img_dir, tf), batch_size=batch_size,
                      shuffle=shuffle, num_workers=2, pin_memory=True)
