# Training loop and single-experiment runner.
import random
import numpy as np
import torch
import torch.nn as nn
from config import device, EPOCHS, LR, CACHE_DIR
from data import loader, stratified_subsample, train_tf
from models import build_model
from evaluate import predict, quadratic_kappa

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def train_model(model, train_loader, epochs=EPOCHS, lr=LR):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
    return model

def run_experiment(arm, train_df, val_loader, fraction, seed, ssl_ckpt=None, epochs=EPOCHS):
    set_seed(seed)
    sub = stratified_subsample(train_df, fraction, seed)
    tl = loader(sub, CACHE_DIR, train_tf, shuffle=True)
    model = train_model(build_model(arm, ssl_ckpt=ssl_ckpt), tl, epochs=epochs)
    gts, preds, _ = predict(model, val_loader)
    return quadratic_kappa(gts, preds), len(sub)
