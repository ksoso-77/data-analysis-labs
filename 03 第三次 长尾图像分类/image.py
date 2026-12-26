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


pred = np.zeros((4, len(y)), int)
folds = []
for i, j in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
    scores = models(i, x[j])
    # known proportions, rounded by largest remainders without using validation labels
    q = np.bincount(y) * len(j) / len(y)
    c = q.astype(int)
    c[np.argsort(c - q)[: len(j) - sum(c)]] += 1
    for k, r in enumerate(scores):
        pred[k, j] = r.argmax(1) if k < 2 else assign(r, c, k == 3)
    folds.append([f1_score(y[j], z[j], average="macro") for z in pred])
f = np.array([f1_score(y, z, average="macro") for z in pred])
print(np.round(folds, 4), f, flush=True)
best = f.argmax()
print(
    best,
    f1_score(y, pred[best], average=None),
    confusion_matrix(y, pred[best]),
    flush=True,
)
np.savez(
    "run/metrics.npz",
    folds=folds,
    f=f,
    cm=confusion_matrix(y, pred[best]),
    per=f1_score(y, pred[best], average=None),
    y=y,
    pred=pred,
)
if Path("test.npy").exists():
    h = normalize(np.load("test.npy").astype(float))
    r = models(np.arange(len(y)), h)[best]
    out = pd.read_csv(p / "sample_submission.csv")
    out["label"] = assign(r, np.bincount(y), best == 3) if best >= 2 else r.argmax(1)
    out.to_csv("run/image.csv", index=False)
