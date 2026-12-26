from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"
import zipfile
folder = Path("第三次")
if not (folder / "train.csv").exists():
    with zipfile.ZipFile(next((desktop / "第三次").glob("*.zip"))) as data_zip:
        data_zip.extractall(folder)
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

threadpool_limits(1)
p = Path("第三次")
y = pd.read_csv(p / "train.csv").label.values
x = normalize(np.load("train.npy").astype(float))
text = normalize(np.load("text.npy").astype(float))


def models(i, h):
    c = np.bincount(y[i])
    clf = LogisticRegression(C=100, max_iter=1000, class_weight="balanced").fit(
        x[i], y[i]
    )
    a = clf.decision_function(h)
    b = h @ text.T * 100
    u = a * 0.6 + b
    H = x[i] - x[i].mean(0)
    D = (
        (h - x[i].mean(0))
        @ H.T
        @ np.linalg.solve(H @ H.T + 0.1 * np.eye(len(i)), np.eye(10)[y[i]])
    )
    return [a, u, u, 20 * D + b]


def assign(u, count, balance=False):
    if balance:
        u = np.exp(u - u.max(1, keepdims=True))
        for _ in range(60):
            u = u / u.sum(0) * count
            u = u / u.sum(1, keepdims=True)
    classes = np.repeat(np.arange(10), count)
    return classes[linear_sum_assignment(-u[:, classes])[1]]


from collections import defaultdict

res = defaultdict(lambda: np.zeros(len(y), int))
for i, j in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
    a = models(i, x[j])[0]
    b = x[j] @ text.T * 100
    q = np.bincount(y) * len(j) / len(y)
    c = q.astype(int)
    c[np.argsort(c - q)[: len(j) - sum(c)]] += 1
    H = x[i] - x[i].mean(0)
    D = (
        (x[j] - x[i].mean(0))
        @ H.T
        @ np.linalg.solve(H @ H.T + 0.1 * np.eye(len(i)), np.eye(10)[y[i]])
    )
    for name, r in [("lr", a), ("ridge", D * 10)]:
        for w in [0.25, 0.5, 1, 2, 4]:
            u = r * w + b
            res[name, w, 0][j] = assign(u, c)
            for t in [0.5, 1, 2]:
                h = np.exp((u - u.max(1, keepdims=True)) / t)
                for _ in range(60):
                    h = h / h.sum(0) * c
                    h = h / h.sum(1, keepdims=True)
                res[name, w, t][j] = assign(h, c)
print(
    sorted(
        [(round(f1_score(y, z, average="macro"), 5), key) for key, z in res.items()],
        reverse=True,
    )[:12]
)
