from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path("run").mkdir(exist_ok=True)
desktop = Path.home() / "Desktop"
# Lowercase ASCII words and standalone periods only.
import torch as t, torch.nn.functional as F, numpy as np, gzip, hashlib

t.set_num_threads(3)
merges = [
    tuple(s.split())
    for s in gzip.open("bpe.gz", "rt", encoding="utf8").read().splitlines()[1:48895]
]
vocab = {a + b: i + 512 for i, (a, b) in enumerate(merges)}
rank = {pair: i for i, pair in enumerate(merges)}


def tokens(s):
    a = list(s)
    a[-1] += "</w>"
    while len(a) > 1:
        r, i = min((rank.get(pair, 99999), i) for i, pair in enumerate(zip(a, a[1:])))
        if r == 99999:
            break
        a[i : i + 2] = [a[i] + a[i + 1]]
    return [vocab.get(k, ord(k[0]) - 33 + 256 * int(k.endswith("</w>"))) for k in a]


names = "airplane automobile bird cat deer dog frog horse ship truck".split()
prompts = [
    "a photo of a {} .",
    "a blurry photo of a {} .",
    "a low resolution photo of a {} .",
    "a small photo of a {} .",
    "a photo of the {} .",
    "a pixelated photo of a {} .",
    "a cropped photo of a {} .",
    "a bad photo of a {} .",
]
rows = [
    [49406] + sum([tokens(s) for s in p.format(c).split()], []) + [49407]
    for p in prompts
    for c in names
]
ids = t.tensor([a + [0] * (max(map(len, rows)) - len(a)) for a in rows])
with open("large.pt", "rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
    )
net = t.jit.load("large.pt", map_location="cpu")
w = {k: v.float() for k, v in net.state_dict().items() if not k.startswith("visual")}
del net


def ln(x, s):
    return F.layer_norm(x, (768,), w[s + ".weight"], w[s + ".bias"])


def fc(x, s):
    return F.linear(x, w[s + ".weight"], w[s + ".bias"])


b, n = ids.shape
x = w["token_embedding.weight"][ids] + w["positional_embedding"][:n]
for i in range(12):
    s = f"transformer.resblocks.{i}."
    a = F.linear(
        ln(x, s + "ln_1"), w[s + "attn.in_proj_weight"], w[s + "attn.in_proj_bias"]
    )
    q, k, v = a.reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4)
    x = x + fc(
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        .transpose(1, 2)
        .reshape(b, n, 768),
        s + "attn.out_proj",
    )
    h = fc(ln(x, s + "ln_2"), s + "mlp.c_fc")
    x = x + fc(h * t.sigmoid(1.702 * h), s + "mlp.c_proj")
z = ln(x, "ln_final")[t.arange(b), ids.argmax(1)] @ w["text_projection"]
np.save("text.npy", F.normalize(z).view(-1, 10, 768).mean(0).numpy())
