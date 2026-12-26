from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"

def local_file(name):
    if Path(name).exists():
        return Path(name)
    folder = "第二次" if "ground_truth" in name else "第二次"
    return desktop / folder / name

import numpy as np, pandas as pd
from time import perf_counter
from scipy.special import expit
from sklearn.neighbors import KNeighborsClassifier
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


X, T = U[:n], U[n:]
for k in [3, 5, 7, 11]:
    m = KNeighborsClassifier(k, algorithm="brute").fit(X, y)
    m.predict(T)
    times = []
    for _ in range(9):
        start = perf_counter()
        pred = m.predict(T)
        times.append(perf_counter() - start)
    print(k, np.median(times), result(pred)[:2])
plt.figure(figsize=(6, 2.6))
for r in [0.1, 0.01, 0.001, 0.0001]:
    rng = np.random.default_rng(42)
    W = rng.normal(0, 0.25, (16, 16))
    B = np.zeros(16)
    V = rng.normal(0, 0.25, 16)
    D = 0.0
    curve = []
    for epoch in range(500):
        H = np.maximum(0, X @ W + B)
        L = H @ V + D
        curve.append(loss(L))
        e = (expit(L) - y) / n
        dh = e[:, None] * V * (H > 0)
        W -= r * X.T @ dh
        B -= r * dh.sum(0)
        V -= r * H.T @ e
        D -= r * e.sum()
    print(r, curve[0], curve[-1], result(expit(np.maximum(0, T @ W + B) @ V + D))[:2])
    plt.plot(curve, label=str(r))
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("BCE")
plt.tight_layout()
plt.savefig("run/ann.png", dpi=180)
