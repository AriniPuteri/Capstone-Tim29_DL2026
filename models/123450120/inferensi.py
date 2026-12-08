"""Inferensi CNN Tim 29 dari berkas ONNX (kartu #27). Hanya memakai data validasi, bukan data uji.

    python3 models/123450120/inferensi.py

Mencetak ukuran berkas (KB), latensi satu contoh di CPU (ms, median), akurasi validasi, dan tabel
contoh prediksi vs label. Tabel yang sama ditulis ke results/123450120/inferensi.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
HERE = Path(__file__).resolve().parent


def main() -> None:
    import onnxruntime as ort
    from src.protokol import data

    onnx_path = HERE / "cnn.onnx"
    _, _, Xva, yva, _, _ = data.muat()
    sesi = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    pred = np.array([int(sesi.run(None, {"x": Xva[i:i + 1].astype(np.float32)})[0].argmax()) for i in range(len(Xva))])
    akurasi = float((pred == np.asarray(yva)).mean())

    x0 = Xva[:1].astype(np.float32)
    for _ in range(20):
        sesi.run(None, {"x": x0})
    waktu = []
    for _ in range(300):
        t0 = time.perf_counter()
        sesi.run(None, {"x": x0})
        waktu.append((time.perf_counter() - t0) * 1000)
    ms = float(np.median(waktu))

    idx = np.linspace(0, len(Xva) - 1, 5).astype(int)
    baris = ["| contoh (indeks validasi) | prediksi | label |", "|---|---|---|"]
    baris += [f"| {int(i)} | {int(pred[i])} | {int(yva[i])} |" for i in idx]
    kb = onnx_path.stat().st_size / 1024
    ringkas = (f"Ukuran berkas ONNX: {kb:.1f} KB. Latensi satu contoh (CPU, median 300 kali): {ms:.3f} ms. "
               f"Akurasi pada {len(Xva)} contoh validasi: {akurasi:.4f}.")
    teks = ringkas + "\n\n" + "\n".join(baris) + "\n"
    print(teks)
    out = AKAR / "results" / "123450120" / "inferensi.md"
    out.write_text(teks, encoding="utf-8")
    print(f"ditulis: {out.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
