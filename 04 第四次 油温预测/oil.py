from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"
import zipfile
folder = Path("第四次")
if not (folder / "train_x.npy").exists():
    with zipfile.ZipFile(next((desktop / "第四次").glob("*.zip"))) as data_zip:
        data_zip.extractall(folder)
import torch as t, numpy as np
from torch import nn
from pathlib import Path

t.set_num_threads(4)
t.manual_seed(42)
p = Path("第四次")


def data(name):
    x = np.load(p / (name + ".npy"))
    if x.ndim == 2:
        return t.tensor(x)
    m = x[:, :, 4].copy()
    for j in range(1, 168):
        m[:, j] = np.where(m[:, j] == 0, m[:, j - 1], m[:, j])
    return t.tensor(np.concatenate([x, m[:, :, None]], 2)).transpose(1, 2).contiguous()


x, y, z = map(data, ["train_x", "train_y", "test_x"])
idx = t.randperm(len(x))
v, a = idx[:2000], idx[2000:]


def score(pred):
    e = (pred - y[v]).abs()
    return [round(float(k.mean()), 5) for k in [e, *e.chunk(4, 1)]]


def linear(k):
    def features(b):
        h = b[:, :k, 72:].transpose(1, 2).reshape(-1, k)
        return t.cat([h, t.ones_like(h[:, :1])], 1)

    w = t.linalg.lstsq(features(x[a]), y[a].flatten()).solution
    print(k, score((features(x[v]) @ w).reshape(-1, 96)))


linear(6)
linear(7)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConstantPad1d((2 * d, 0), 0),
            nn.Conv1d(32, 32, 3, dilation=d),
            nn.SiLU(),
            nn.Conv1d(32, 32, 1),
        )

    def forward(self, h):
        return h + self.net(h)


model = nn.Sequential(
    nn.Conv1d(7, 32, 1), *[Block(2**i) for i in range(7)], nn.Conv1d(32, 1, 1)
)


def predict(b):
    return model(b)[:, 0, 72:] * 8 + 37


opt = t.optim.AdamW(model.parameters(), lr=0.003)
for epoch in range(32):
    if epoch in (16, 24, 29):
        opt.param_groups[0]["lr"] *= 0.35
    for i in a[t.randperm(len(a))].split(128):
        loss = nn.functional.smooth_l1_loss(predict(x[i]), y[i], beta=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        pred = t.cat([predict(b) for b in x[v].split(128)])
        print(epoch + 1, score(pred), flush=True)
        if epoch in (3, 9, 15, 23, 28, 31):
            header = (
                (p / "sample_submission.csv")
                .read_text(encoding="utf-8-sig")
                .splitlines()[0]
            )
            out = t.cat([predict(b) for b in z.split(128)]).numpy()
            np.savetxt(
                "run/oil.csv",
                np.column_stack([np.arange(len(out)), out]),
                fmt=["%d"] + ["%.6f"] * 96,
                delimiter=",",
                header=header,
                comments="",
            )
            np.save("run/oil_val.npy", np.stack([y[v].numpy(), pred.numpy()]))
