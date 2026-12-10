"""Ablation dan penyempurnaan Sprint 2 jalur Transformer (Tim 29).

    py models/123450028/ablation_sprint2.py --seed 1                      # semua varian
    py models/123450028/ablation_sprint2.py --seed 1 --varian dasar patch9

Satu seed per varian (cukup untuk ablation). Skrip ini TIDAK menyentuh
results/<nim>/metrics.json dan TIDAK menjalankan data uji (--final dilarang di Sprint 2).
Hasil ditulis ke results/<nim>/ablation_sprint2.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # hindari error memori OpenBLAS

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name
KELAS = 10

# Varian: nama -> (deskripsi, parameter yang berbeda dari "dasar")
DASAR = dict(panjang=7, d_model=32, head=4, lapis=2, dropout=0.2, posisi=True,
             epoch=100, lr=1e-3, wd=1e-2, batch=32, split="partisipan", label="asli")
VARIAN = {
    "dasar":          ("Konfigurasi Sprint 1 (patch 7, 100 epoch, lr 1e-3)", {}),
    "patch9":         ("Panjang patch 9 (14 token)", dict(panjang=9)),
    "patch21":        ("Panjang patch 21 (6 token)", dict(panjang=21)),
    "tanpa_posisi":   ("Tanpa embedding posisi", dict(posisi=False)),
    "tanpa_dropout":  ("Tanpa dropout", dict(dropout=0.0)),
    "epoch300_lr3e3": ("300 epoch, lr 3e-3", dict(epoch=300, lr=3e-3)),
    "split_acak_S0":  ("S0: split acak per contoh (latih+val digabung)", dict(split="acak")),
    "label_diacak":   ("Kontrol: label latih diacak (lantai tebakan acak)", dict(label="diacak")),
    "split_acak_S0_ep300": ("S0 + 300 epoch, lr 3e-3", dict(split="acak", epoch=300, lr=3e-3)),
    "label_diacak_ep300":  ("Kontrol label diacak + 300 epoch, lr 3e-3", dict(label="diacak", epoch=300, lr=3e-3)),
    "dasar_ep300": ("S1 per partisipan + 300 epoch, lr 3e-3", dict(epoch=300, lr=3e-3)),
}


def jadi_patch(X, panjang: int) -> torch.Tensor:
    X = torch.tensor(np.asarray(X, dtype=np.float32))          # (N, 2, 63)
    assert X.shape[2] % panjang == 0, "panjang patch harus membagi 63 (3, 7, 9, 21, 63)"
    return X.reshape(len(X), -1, panjang)


class TransformerPatch(nn.Module):
    def __init__(self, n_token, panjang, d_model, head, lapis, dropout, posisi):
        super().__init__()
        self.proyeksi = nn.Linear(panjang, d_model)
        self.posisi = nn.Parameter(torch.randn(1, n_token, d_model) * 0.02) if posisi else None
        blok = nn.TransformerEncoderLayer(d_model, head, dim_feedforward=2 * d_model,
                                          dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(blok, lapis, enable_nested_tensor=False)
        self.kepala = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, KELAS))

    def forward(self, x):
        h = self.proyeksi(x)
        if self.posisi is not None:
            h = h + self.posisi
        return self.kepala(self.encoder(h).mean(dim=1))


def macro_f1(y_true, y_pred) -> float:
    """F1-makro atas kelas yang muncul di label atau prediksi (setara sklearn default)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    skor = []
    for k in np.union1d(y_true, y_pred):
        tp = np.sum((y_true == k) & (y_pred == k))
        fp = np.sum((y_true != k) & (y_pred == k))
        fn = np.sum((y_true == k) & (y_pred != k))
        skor.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(skor))


def siapkan_data(cfg: dict, seed: int):
    Xtr, ytr, Xva, yva, _, _ = data.muat()                      # data uji TIDAK dipakai
    Xtr, Xva = np.asarray(Xtr), np.asarray(Xva)
    ytr, yva = np.asarray(ytr, dtype=np.int64), np.asarray(yva, dtype=np.int64)
    if cfg["split"] == "acak":                                  # S0: orang sama di latih dan val
        X, y = np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva])
        urut = np.random.RandomState(seed).permutation(len(X))
        n_val = len(Xva)
        va, tr = urut[:n_val], urut[n_val:]
        Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    if cfg["label"] == "diacak":
        ytr = np.random.RandomState(seed).permutation(ytr)
    return Xtr, ytr, Xva, yva


def jalankan(nama: str, seed: int) -> dict:
    deskripsi, ubah = VARIAN[nama]
    cfg = {**DASAR, **ubah}
    np.random.seed(seed)
    torch.manual_seed(seed)
    Xtr, ytr, Xva, yva = siapkan_data(cfg, seed)
    X, y = jadi_patch(Xtr, cfg["panjang"]), torch.tensor(ytr)
    Xv = jadi_patch(Xva, cfg["panjang"])

    model = TransformerPatch(X.shape[1], cfg["panjang"], cfg["d_model"], cfg["head"],
                             cfg["lapis"], cfg["dropout"], cfg["posisi"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(1, cfg["epoch"] + 1):
        model.train()
        urut = torch.randperm(len(X), generator=gen)
        total = 0.0
        for i in range(0, len(X), cfg["batch"]):
            idx = urut[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if ep == 1 or ep % 50 == 0 or ep == cfg["epoch"]:
            print(f"  [{nama}] epoch {ep:3d}  loss latih {total / len(X):.4f}")
    model.eval()
    with torch.no_grad():
        acc_latih = (model(X).argmax(1) == y).float().mean().item()
        pred = model(Xv).argmax(1).numpy()
    hasil = dict(
        deskripsi=deskripsi, seed=seed, n_latih=int(len(X)), n_val=int(len(Xv)),
        n_token=int(X.shape[1]), n_parameter=int(sum(p.numel() for p in model.parameters())),
        akurasi_latih=round(acc_latih, 4),
        val_acc=round(float((pred == yva).mean()), 4),
        val_macro_f1=round(macro_f1(yva, pred), 4),
        distribusi_prediksi=np.bincount(pred, minlength=KELAS).tolist(),
        durasi_detik=round(time.time() - t0, 1),
    )
    print(f"  => {nama}: val_acc {hasil['val_acc']}  val_macro_f1 {hasil['val_macro_f1']}  "
          f"akurasi latih {hasil['akurasi_latih']}  ({hasil['durasi_detik']} s)")
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--varian", nargs="*", default=list(VARIAN), choices=list(VARIAN))
    a = ap.parse_args()
    out = AKAR / "results" / NIM / "ablation_sprint2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    semua = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for nama in a.varian:
        print(f"Varian {nama}: {VARIAN[nama][0]}")
        semua[nama] = jalankan(nama, a.seed)
        out.write_text(json.dumps(semua, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
