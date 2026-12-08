"""Ekspor CNN1D Tim 29 ke ONNX (kartu #27, purwarupa B-min).

    python3 models/123450120/ekspor_onnx.py [--seed 1]

Melatih ulang dengan konfigurasi akhir (seed yang sama, deterministik), menyimpan bobot, lalu
mengekspor ke models/123450120/cnn.onnx dan memeriksa bahwa keluaran ONNX sama dengan PyTorch.
Tidak menulis ke results/ dan tidak mengubah run.py yang dipakai run_all.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("run_cnn", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    bobot = HERE / f"cnn_seed{a.seed}.pt"
    onnx_path = HERE / "cnn.onnx"
    run.latih_dan_prediksi(a.seed, final=False, simpan_model=str(bobot))

    model = run.CNN1D(kanal_masuk=2, jumlah_kelas=run.JUMLAH_KELAS, dropout=run.DROPOUT)
    model.load_state_dict(torch.load(bobot))
    model.eval()
    contoh = torch.zeros(1, 2, 63)
    try:
        torch.onnx.export(model, contoh, str(onnx_path), input_names=["x"], output_names=["logit"], dynamo=False)
    except Exception as e:  # versi torch tanpa jalur lama: pakai pengekspor bawaan
        print(f"(jalur lama gagal: {type(e).__name__}; memakai pengekspor bawaan)")
        torch.onnx.export(model, contoh, str(onnx_path), input_names=["x"], output_names=["logit"])
    print(f"tersimpan: {onnx_path.relative_to(AKAR)}  ({onnx_path.stat().st_size / 1024:.1f} KB)")

    import onnxruntime as ort
    from src.protokol import data
    _, _, Xva, _, _, _ = data.muat()
    sesi = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    selisih = 0.0
    for i in range(len(Xva)):
        x = Xva[i:i + 1].astype(np.float32)
        with torch.no_grad():
            ref = model(torch.tensor(x)).numpy()
        selisih = max(selisih, float(np.abs(sesi.run(None, {"x": x})[0] - ref).max()))
    print(f"selisih maksimum logit ONNX vs PyTorch pada {len(Xva)} contoh validasi: {selisih:.2e}")


if __name__ == "__main__":
    main()
