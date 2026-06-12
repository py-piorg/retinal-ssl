# Data-efficiency sweep across arms, label fractions, and seeds.
import numpy as np
from config import FRACTIONS, SEEDS, CACHE_DIR
from data import eval_tf, loader
from train import run_experiment

def data_efficiency_sweep(arms, train_df, val_df, ssl_ckpt=None):
    val_loader = loader(val_df, CACHE_DIR, eval_tf, shuffle=False)
    results = {a: {f: [] for f in FRACTIONS} for a in arms}
    for arm in arms:
        ck = ssl_ckpt if arm == "ssl" else None
        for f in FRACTIONS:
            for s in SEEDS:
                qwk, n = run_experiment(arm, train_df, val_loader, f, s, ssl_ckpt=ck)
                results[arm][f].append(qwk)
            print(arm.ljust(9), str(int(f * 100)).rjust(4) + "%",
                  " QWK %.3f" % np.mean(results[arm][f]))
    return results
