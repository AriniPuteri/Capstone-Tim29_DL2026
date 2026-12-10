"""Diagnostik geser label (L0 vs L1 +3) untuk Tim 29, tanpa model dalam.

    py models/123450028/diagnostik_geser.py

Membaca data/sesi_meja_tim29.npz langsung (kunci X, angka, partisipan). Hanya memakai
partisipan 0..6 (P01-P07). Partisipan 7 (P08, data uji) TIDAK disentuh. Protokol dan
muat() tidak diubah; hasil hanya dicetak dan disimpan ke results/<nim>/diagnostik_geser.json.

Untuk tiap geser s (np.roll(y, s) pada urutan 240 kondisi) dihitung dua akurasi:
  - LOPO : nearest-centroid, leave-one-participant-out (generalisasi antarpartisipan)
  - 1NN5 : 1-NN dengan 5-fold acak per contoh (peka terhadap pengulangan orang yang sama)
Tebakan acak = 0,10. Bila geser yang benar ada, salah satu s harus menonjol.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
NIM = Path(__file__).resolve().parent.name
BERKAS = AKAR / "data" / "sesi_meja_tim29.npz"
GESER = list(range(-8, 9))


def standar(Xtr, Xte):
    m, s = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    return (Xtr - m) / s, (Xte - m) / s


def acc_lopo(X, y, pid) -> float:
    benar = 0
    for p in np.unique(pid):
        te, tr = pid == p, pid != p
        Xtr, Xte = standar(X[tr], X[te])
        pusat = np.stack([Xtr[y[tr] == k].mean(0) if np.any(y[tr] == k) else np.full(X.shape[1], 1e9)
                          for k in range(10)])
        d = ((Xte[:, None, :] - pusat[None]) ** 2).sum(-1)
        benar += int((d.argmin(1) == y[te]).sum())
    return benar / len(y)


def acc_1nn_lipat(X, y, lipat: int = 5, seed: int = 0) -> float:
    urut = np.random.RandomState(seed).permutation(len(X))
    bagian = np.array_split(urut, lipat)
    benar = 0
    for f in range(lipat):
        te = bagian[f]
        tr = np.concatenate([bagian[g] for g in range(lipat) if g != f])
        Xtr, Xte = standar(X[tr], X[te])
        d = ((Xte[:, None, :] - Xtr[None]) ** 2).sum(-1)
        benar += int((y[tr][d.argmin(1)] == y[te]).sum())
    return benar / len(y)


def main() -> None:
    d = np.load(BERKAS)
    print("kunci npz:", d.files)
    X = d["X"].astype(np.float64)
    y = d["angka"].astype(np.int64)
    pid = d["partisipan"].astype(np.int64)
    print("bentuk X:", X.shape, "| jumlah kondisi:", len(y))
    jalan, awal = [], 0
    for i in range(1, len(pid) + 1):
        if i == len(pid) or pid[i] != pid[awal]:
            jalan.append((int(pid[awal]), i - awal)); awal = i
    print("urutan partisipan (pid, jumlah berturut-turut):", jalan)

    ada = pid <= 6                                   # P08 (pid 7) tidak dipakai
    Xf = X.reshape(len(X), -1)
    hasil = {}
    print("\n geser | LOPO nearest-centroid | 1-NN acak 5-lipat   (acak = 0,10)")
    for s in GESER:
        ys = np.roll(y, s)
        a = acc_lopo(Xf[ada], ys[ada], pid[ada])
        b = acc_1nn_lipat(Xf[ada], ys[ada])
        hasil[str(s)] = dict(lopo=round(a, 4), nn1_acak=round(b, 4))
        tanda = "  <- np.roll(y,-3) dari PROTOKOL" if s == -3 else ("  <- asli" if s == 0 else "")
        print(f" {s:+4d}  |        {a:.3f}          |       {b:.3f}{tanda}")
    terbaik = max(GESER, key=lambda s: hasil[str(s)]["nn1_acak"])
    print(f"\ngeser terbaik menurut 1-NN acak: {terbaik:+d} ({hasil[str(terbaik)]['nn1_acak']:.3f}); "
          f"asli (0): {hasil['0']['nn1_acak']:.3f}")
    out = AKAR / "results" / NIM / "diagnostik_geser.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(n=int(ada.sum()), blok=jalan, hasil=hasil), indent=2), encoding="utf-8")
    print("tersimpan:", out)


if __name__ == "__main__":
    main()