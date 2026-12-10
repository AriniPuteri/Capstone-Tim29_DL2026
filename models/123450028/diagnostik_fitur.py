import csv
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

d = np.load(AKAR / "data" / "sesi_meja_tim29.npz")
X, y, pid, no = d["X"], d["angka"], d["partisipan"], d["no"]
with open(AKAR / "data" / "periksa-isyarat.csv") as f:
    m = {int(r["no"]): int(r["sesuai"]) for r in csv.DictReader(f)}
sesuai = np.array([m[int(k)] == 1 for k in no])


def fitur(mode):
    A = X.reshape(len(X), 2, -1)
    if mode == "mentah":
        F = A.mean(1)
    elif mode == "kisi49":
        F = A[:, :, :49].mean(1)
    elif mode == "kisi49_bersih":  # buang kecerahan dan kontras global
        B = A[:, :, :49].mean(1)
        F = (B - B.mean(-1, keepdims=True)) / (B.std(-1, keepdims=True) + 1e-6)
    else:  # tambahan14
        F = A[:, :, 49:].mean(1)
    return (F - F.mean(0)) / (F.std(0) + 1e-6)


def geser_blok(s):
    ys, valid = y.copy(), np.ones(len(y), bool)
    for p in np.unique(pid):
        idx = np.where(pid == p)[0]
        ys[idx] = np.roll(y[idx], s)
        if s > 0:
            valid[idx[:s]] = False
        elif s < 0:
            valid[idx[s:]] = False
    return ys, valid


def lopo_centroid(F, ys, valid):
    benar = total = 0
    for p in np.unique(pid):
        te, tr = (pid == p) & valid, (pid != p) & valid
        mu = np.stack([F[tr & (ys == c)].mean(0) for c in range(10)])
        dist = ((F[te][:, None, :] - mu[None]) ** 2).sum(-1)
        benar += int((dist.argmin(1) == ys[te]).sum())
        total += int(te.sum())
    return benar / total


def nn_acak(F, ys, valid, k=5):
    idx = np.where(valid)[0]
    np.random.default_rng(0).shuffle(idx)
    lipat = np.array_split(idx, k)
    benar = 0
    for i in range(k):
        te = lipat[i]
        tr = np.concatenate([lipat[j] for j in range(k) if j != i])
        dist = ((F[te][:, None, :] - F[tr][None]) ** 2).sum(-1)
        benar += int((ys[tr][dist.argmin(1)] == ys[te]).sum())
    return benar / len(idx)


print("acak = 0,10")
print(f"{'fitur':14} {'subset':7} {'geser':>5} | LOPO-centroid | 1-NN acak 5-lipat")
for mode in ["mentah", "kisi49", "kisi49_bersih", "tambahan14"]:
    F = fitur(mode)
    for nama, filt in [("semua", np.ones(len(y), bool)), ("sesuai", sesuai)]:
        for s in [0, -3, 3]:
            ys, valid = geser_blok(s)
            valid = valid & filt
            print(f"{mode:14} {nama:7} {s:+5d} |     {lopo_centroid(F, ys, valid):.3f}     |      {nn_acak(F, ys, valid):.3f}")