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
import torch as t, torch.nn.functional as F, numpy as np, csv, hashlib
from pathlib import Path
from PIL import Image

t.set_num_threads(6)
p = Path("第三次")
with open("large.pt", "rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
    )
net = t.jit.load("large.pt", map_location="cpu")
w = {k: v.float() for k, v in net.visual.state_dict().items()}
del net


def layer(x, name):
    return F.layer_norm(x, (1024,), w[name + ".weight"], w[name + ".bias"])


def fc(x, name):
    return F.linear(x, w[name + ".weight"], w[name + ".bias"])


@t.no_grad()
def encode(x):
    x = F.conv2d(x, w["conv1.weight"], stride=14).flatten(2).transpose(1, 2)
    b = len(x)
    x = layer(
        t.cat([w["class_embedding"].expand(b, 1, -1), x], 1)
        + w["positional_embedding"],
        "ln_pre",
    )
    for i in range(24):
        s = f"transformer.resblocks.{i}."
        qkv = F.linear(
            layer(x, s + "ln_1"),
            w[s + "attn.in_proj_weight"],
            w[s + "attn.in_proj_bias"],
        )
        q, k, v = qkv.reshape(b, 257, 3, 16, 64).permute(2, 0, 3, 1, 4)
        x = x + fc(
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(b, 257, 1024),
            s + "attn.out_proj",
        )
        h = fc(layer(x, s + "ln_2"), s + "mlp.c_fc")
        x = x + fc(h * t.sigmoid(1.702 * h), s + "mlp.c_proj")
    return layer(x[:, 0], "ln_post") @ w["proj"]


for folder, file in [("train", "train.csv"), ("test", "sample_submission.csv")]:
    ids = [r["image_id"] for r in csv.DictReader(open(p / file))]
    out = []
    for start in range(0, len(ids), 8):
        a = np.stack(
            [
                np.asarray(
                    Image.open(p / folder / (i + ".png"))
                    .convert("RGB")
                    .resize((224, 224), Image.Resampling.BICUBIC)
                )
                for i in ids[start : start + 8]
            ]
        )
        x = (
            t.tensor(a) / 255 - t.tensor([0.48145466, 0.4578275, 0.40821073])
        ) / t.tensor([0.26862954, 0.26130258, 0.27577711])
        out.append(encode(x.permute(0, 3, 1, 2)).numpy())
        if start % 40 == 0:
            print(folder, start, flush=True)
    np.save(folder + ".npy", np.vstack(out))
