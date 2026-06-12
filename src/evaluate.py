# Metrics: kappa, referable-DR AUC, calibration error.
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (cohen_kappa_score, roc_auc_score,
                             average_precision_score, confusion_matrix)
from config import device

@torch.no_grad()
def predict(model, dl):
    model.eval()
    preds, gts, probs = [], [], []
    for x, y in dl:
        out = F.softmax(model(x.to(device)), 1).cpu().numpy()
        preds += out.argmax(1).tolist()
        probs.append(out)
        gts += y.tolist()
    return np.array(gts), np.array(preds), np.concatenate(probs)

def quadratic_kappa(gts, preds):
    return cohen_kappa_score(gts, preds, weights="quadratic")

def referable_auc(gts, probs, threshold_grade=2):
    y = (gts >= threshold_grade).astype(int)
    p = probs[:, threshold_grade:].sum(1)
    return roc_auc_score(y, p), average_precision_score(y, p)

def expected_calibration_error(gts, probs, n_bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == gts).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return ece

def confusion(gts, preds):
    return confusion_matrix(gts, preds)
