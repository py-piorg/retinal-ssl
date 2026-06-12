# Plot the data-efficiency curve.
import numpy as np
import matplotlib.pyplot as plt
from config import FRACTIONS

def plot_data_efficiency(results, out_path=None):
    xs = [f * 100 for f in FRACTIONS]
    plt.figure(figsize=(6, 4))
    for arm, res in results.items():
        m = [np.mean(res[f]) for f in FRACTIONS]
        sd = [np.std(res[f]) for f in FRACTIONS]
        plt.errorbar(xs, m, yerr=sd, marker="o", capsize=4, label=arm)
    plt.xscale("log")
    plt.xticks(xs, [("%g%%" % x) for x in xs])
    plt.xlabel("Labeled training data (%)")
    plt.ylabel("Validation QWK")
    plt.title("Data-efficiency by pretraining method")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.show()
