"""Jalur CNN Tim 29: CNN 1D untuk klasifikasi angka isyarat 0-9.

    python3 models/123450120/run.py --seed 1 [--final]
    python3 models/123450120/run.py --seed 1 --sumber simulasi   # uji kerangka, tidak menulis results/
    python3 models/123450120/run.py --seed 1 --geser 3           # ablasi Sprint 2: label digeser +3, diagnostik saja
    python3 models/123450120/run.py --seed 1 --split acak        # ablasi Sprint 2: split acak (bukan per partisipan), diagnostik saja

Masukan dari src.protokol.data.muat(): X berbentuk (N, 2, 63) = 2 frame aktif x 63 fitur.
Kedua frame diperlakukan sebagai 2 kanal, dan konvolusi 1D berjalan di sepanjang 63 fitur.

Ablasi Sprint 2 (--geser, --split) membaca berkas data mentah yang sama dengan
src.protokol.data.muat() (data/sesi_meja_tim29.npz), TANPA mengubah src/protokol/data.py
yang beku. Hasil ablasi tidak ditulis ke results/ (hanya dicetak di layar) supaya tidak
menimpa metrics.json resmi; hanya konfigurasi akhir (geser=0, split=per_partisipan,
sumber=primer) yang menulis ke results/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"
JUMLAH_KELAS = 10

# konfigurasi Sprint 1 (penyetelan di Sprint 2)
EPOCH = 150
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
BATCH = 32


class CNN1D(nn.Module):
    def __init__(self, kanal_masuk: int, jumlah_kelas: int, dropout: float):
        super().__init__()
        self.fitur = nn.Sequential(
            nn.Conv1d(kanal_masuk, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.kepala = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32, jumlah_kelas))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kepala(self.fitur(x))


def tetapkan_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def f1_makro(y: np.ndarray, p: np.ndarray) -> float:
    nilai = []
    for c in range(JUMLAH_KELAS):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        if tp + fp + fn:
            nilai.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(nilai)) if nilai else 0.0


def muat_simulasi():
    """Data mode simulasi (pemotong jendela tim), dibagi per partisipan seperti data.muat()."""
    from src.common import manifest, split
    from src.protokol.pemotong_jendela import PANJANG_JENDELA, buat_sesi_simulasi, potong_jendela_kondisi

    d = np.load(buat_sesi_simulasi(manifest.AKAR / "data" / "simulasi_t29", seed=split.SEED_SPLIT))
    lm, y, pid, kiri = d["landmarks"], d["angka"].astype(np.int64), d["partisipan"].astype(np.int64), d["tangan_kiri"]
    X = np.asarray([potong_jendela_kondisi(lm[i], adalah_tangan_kiri=bool(kiri[i]))[0].reshape(PANJANG_JENDELA, -1)
                    for i in range(len(lm))], dtype=np.float32)
    tr, va, te = (pid <= 5), (pid == 6), (pid == 7)
    assert set(pid[tr]).isdisjoint(pid[va]) and set(pid[tr]).isdisjoint(pid[te]), "kebocoran partisipan"
    mu, sd = X[tr].mean((0, 1), keepdims=True), X[tr].std((0, 1), keepdims=True) + 1e-6
    n = lambda A: ((A - mu) / sd).astype(np.float32)  # noqa: E731  normalisasi dari data latih saja
    return n(X[tr]), y[tr], n(X[va]), y[va], n(X[te]), y[te]


def muat_ablasi(split_mode: str = "per_partisipan", geser: int = 0):
    """Varian data untuk ablasi Sprint 2 (kartu #20): geser label dan/atau split acak.

    Membaca berkas mentah yang sama dengan src.protokol.data.muat() (data/sesi_meja_tim29.npz),
    tanpa mengubah data.py yang beku. split_mode="acak" mengambil proporsi latih/val/uji yang
    sama seperti split per-partisipan asli (180/30/30), hanya urutannya diacak dan tidak lagi
    dikelompokkan per partisipan (jadi ada risiko kebocoran partisipan antar split, yang memang
    menjadi titik ablasi ini).
    """
    from src.common import manifest

    berkas = manifest.AKAR / "data" / "sesi_meja_tim29.npz"
    d = np.load(berkas)
    X = d["X"].astype(np.float32)
    y = d["angka"].astype(np.int64)
    pid = d["partisipan"].astype(np.int64)

    if geser:
        y = (y + geser) % JUMLAH_KELAS

    if split_mode == "per_partisipan":
        mask_train, mask_val, mask_test = (pid <= 5), (pid == 6), (pid == 7)
    elif split_mode == "acak":
        n = len(y)
        n_val, n_test = int((pid == 6).sum()), int((pid == 7).sum())
        urut = np.random.default_rng(2026).permutation(n)
        idx_test, idx_val, idx_train = urut[:n_test], urut[n_test:n_test + n_val], urut[n_test + n_val:]
        mask_train = np.zeros(n, dtype=bool); mask_train[idx_train] = True
        mask_val = np.zeros(n, dtype=bool); mask_val[idx_val] = True
        mask_test = np.zeros(n, dtype=bool); mask_test[idx_test] = True
    else:
        raise ValueError(f"split_mode tidak dikenal: {split_mode}")

    mu = X[mask_train].mean((0, 1), keepdims=True)
    sd = X[mask_train].std((0, 1), keepdims=True) + 1e-6
    norm = lambda A: ((A - mu) / sd).astype(np.float32)  # noqa: E731  normalisasi dari data latih saja
    return (norm(X[mask_train]), y[mask_train], norm(X[mask_val]), y[mask_val],
            norm(X[mask_test]), y[mask_test])


def latih_dan_prediksi(seed: int, final: bool, sumber: str = "primer",
                        split_mode: str = "per_partisipan", geser: int = 0,
                        simpan_model: str | None = None) -> tuple[np.ndarray, np.ndarray | None, int]:
    tetapkan_seed(seed)
    if sumber == "simulasi":
        Xtr, ytr, Xva, yva, Xte, _ = muat_simulasi()
    elif split_mode != "per_partisipan" or geser:
        Xtr, ytr, Xva, yva, Xte, _ = muat_ablasi(split_mode, geser)
    else:
        Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    print(f"sumber data: {sumber} | split: {split_mode} | geser label: {geser} | "
          f"latih {Xtr.shape} | validasi {Xva.shape} | uji {Xte.shape}")
    ke_t = lambda X: torch.tensor(np.asarray(X, dtype=np.float32))  # noqa: E731
    X, y = ke_t(Xtr), torch.tensor(np.asarray(ytr, dtype=np.int64))

    model = CNN1D(kanal_masuk=X.shape[1], jumlah_kelas=JUMLAH_KELAS, dropout=DROPOUT)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, EPOCH + 1):
        model.train()
        urut = torch.randperm(len(X), generator=gen)
        total = 0.0
        for i in range(0, len(X), BATCH):
            idx = urut[i:i + BATCH]
            if len(idx) < 2:          # BatchNorm butuh >= 2 sampel
                continue
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if ep % 25 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss latih {total / len(X):.4f}")

    model.eval()
    if simpan_model:                  # dipakai ekspor_onnx.py (kartu #27); bawaan None = perilaku lama
        torch.save(model.state_dict(), simpan_model)
    with torch.no_grad():
        pred_val = model(ke_t(Xva)).argmax(1).numpy()
        pred_test = model(ke_t(Xte)).argmax(1).numpy() if final and Xte is not None else None
    print(f"parameter: {n_param}  |  keluaran {tuple(model(ke_t(Xva[:1])).shape)}  |  "
          f"F1 validasi (P07): {f1_makro(np.asarray(yva), pred_val):.4f}")
    return pred_val, pred_test, n_param


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--sumber", choices=["primer", "simulasi"], default="primer",
                    help="simulasi: uji kerangka saja, tidak menulis results/ (metrics.json tetap dari data primer)")
    ap.add_argument("--split", choices=["per_partisipan", "acak"], default="per_partisipan",
                    help="ablasi Sprint 2 (kartu #20): acak = split acak (bukan per partisipan), diagnostik saja")
    ap.add_argument("--geser", type=int, default=0,
                    help="ablasi Sprint 2 (kartu #20): geser label sebanyak N kelas (mod 10), diagnostik saja")
    a = ap.parse_args()
    t0 = time.time()
    is_ablasi = a.split != "per_partisipan" or a.geser != 0
    pred_val, pred_test, _ = latih_dan_prediksi(a.seed, a.final, a.sumber, a.split, a.geser)
    durasi = time.time() - t0
    if a.sumber == "simulasi" or is_ablasi:
        print(f"selesai (sumber={a.sumber}, split={a.split}, geser={a.geser}), durasi {durasi:.1f} s; "
              f"results/ tidak diubah (jalankan tanpa --split/--geser untuk hasil resmi)")
        return
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val, dtype=np.int64))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test, dtype=np.int64))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
