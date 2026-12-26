from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"

def local_file(name):
    if Path(name).exists():
        return Path(name)
    folder = "第二次" if "ground_truth" in name else "第一次"
    return desktop / folder / name

import numpy as np, pandas as pd
from time import perf_counter
from scipy.special import expit

import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

threadpool_limits(1)
a, b = [
    pd.read_csv(local_file("titanic_student_" + s + "_polluted.csv")) for s in ["train", "test"]
]
y = a.pop("Survived").to_numpy()
truth = pd.read_csv(local_file("titanic_teacher_test_ground_truth.csv")).Survived.to_numpy()
n = len(a)
x = pd.concat([a, b], ignore_index=True)
print(x.isna().sum().tolist(), x.nunique().tolist())
x.Sex = (
    x.Sex.str.strip()
    .str.lower()
    .replace(dict(m="male", man="male", f="female", woman="female"))
)
x.Pclass = pd.to_numeric(x.Pclass.replace({"First": "1", "Third": "3"}))
x.Embarked = x.Embarked.str.strip().str.upper().str[0].replace("X", np.nan)
x.Cabin = x.Cabin.notna().astype(int)
for c, h in zip(["Pclass", "Age", "SibSp", "Parch", "Fare"], [3, 100, 8, 6, 600]):
    x[c] = x[c].where(x[c].between(int(c == "Pclass"), h))
print(x.isna().sum().tolist())
for c in ["Sex", "Embarked", "Pclass", "SibSp", "Parch"]:
    x[c] = x[c].fillna(x[c][:n].mode()[0])
for c in ["Age", "Fare"]:
    x[c] = x[c].fillna(x.Pclass.map(x[:n].groupby("Pclass")[c].median()))
print(x.nunique().tolist(), x.isna().sum().tolist())
f = (x.Sex == "female").astype(int)
g = x.SibSp + x.Parch + 1
u = pd.DataFrame(
    dict(
        female=f,
        second=x.Pclass == 2,
        third=x.Pclass == 3,
        age=x.Age,
        logfare=np.log1p(x.Fare),
        cabin=x.Cabin,
        C=x.Embarked == "C",
        Q=x.Embarked == "Q",
        sib=x.SibSp,
        par=x.Parch,
        child=x.Age < 14,
        large=g >= 5,
        alone=g == 1,
        female3=f * (x.Pclass == 3),
        boy=(1 - f) * (x.Age < 14),
        small=g.between(2, 4),
    )
).astype(float)
u[:n].assign(Survived=y)[["Survived", *u]].to_csv("run/clean.csv", index=False)
U = ((u - u[:n].mean()) / u[:n].std()).values


def result(p):
    z = (p >= 0.5).astype(int)
    return round((z == truth).mean(), 5), int((z == truth).sum()), z


def loss(p):
    return np.mean(np.logaddexp(0, p) - p * y)


def lr(d, size, rate):
    X = np.c_[np.ones(len(U)), U[:, :d]]
    w = np.zeros(d + 1)
    rng = np.random.default_rng(42)
    curve = []
    start = perf_counter()
    for epoch in range(150):
        ids = rng.permutation(n)
        for j in range(0, n, size):
            i = ids[j : j + size]
            h = X[i]
            w -= rate * (h.T @ (expit(h @ w) - y[i]) / len(i) + 0.006 * np.r_[0, w[1:]])
        curve.append([perf_counter() - start, loss(X[:n] @ w)])
    p = expit(X[n:] @ w)
    print(d, size, rate, curve[-1], result(p)[:2])
    return np.array(curve), p


lr(10, n, 0.3)
fig, axs = plt.subplots(1, 2, figsize=(8, 2.6))
for s, r, label in [(n, 0.3, "BGD"), (1, 0.005, "SGD"), (32, 0.05, "Mini-batch")]:
    c, p = lr(16, s, r)
    if s == 1:
        chosen = p.copy()
    for ax, t in zip(axs, [np.arange(1, 151), c[:, 0]]):
        ax.plot(t, c[:, 1], label=label)
for ax, name in zip(axs, ["Epoch", "Seconds"]):
    ax.set(xlabel=name, ylabel="BCE")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("run/gd.png", dpi=180)
np.savetxt("run/submit.txt", result(chosen)[2], fmt="%d")
