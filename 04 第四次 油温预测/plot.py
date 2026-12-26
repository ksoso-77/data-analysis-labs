from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"
import numpy as np, matplotlib.pyplot as plt
from PIL import Image

a, b = np.load("run/oil_val.npy")
f, ax = plt.subplots(1, 2, figsize=(8, 2.35))
for v, name in zip([a, b], ["Observed", "Forecast"]):
    ax[0].plot(range(1, 97), v[0], label=name, lw=1.25)
ax[0].legend(fontsize=8)
ax[0].set(xlabel="Hour", ylabel="Oil temperature")
ax[1].plot(range(1, 97), np.abs(a - b).mean(0), color="#137567")
ax[1].set(xlabel="Hour", ylabel="Validation MAE", ylim=(0.55, 0.75))
plt.tight_layout()
plt.savefig("run/oil.png", dpi=180)
print(np.abs(a - b).mean(), np.abs(a - b).mean(0).min(), np.abs(a - b).mean(0).max())
print(np.load("run/metrics.npz")["folds"].mean(0))
