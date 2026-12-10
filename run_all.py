"""Satu perintah reproduksi tim (Sprint 2).

    python run_all.py [--seeds 1 2 3] [--hanya <nim> ...] [--tanpa-baseline]

Menjalankan baseline dosen, pembanding non-DL (Random Forest), dan ``models/<nim>/run.py``
setiap anggota untuk tiap seed, lalu merakit ``reports/hasil_komparasi.md`` dari
``results/*/metrics.json``. Evaluasi data uji (--final) dilarang di Sprint 2, jadi
tidak disediakan di sini.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def baca(nim: str) -> dict:
    return json.loads((AKAR / "results" / nim / "metrics.json").read_text("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    ringkas: dict[str, list[dict]] = {}

    if not a.tanpa_baseline:
        jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])

    # pembanding non-DL (Random Forest), tiap seed
    for s in a.seeds:
        jalankan([sys.executable, "pembanding_non_dl.py", "--seed", str(s),
                  "--nim", "baseline_non_dl",
                  "--out", str(AKAR / "results" / "baseline_non_dl")])
        ringkas.setdefault("baseline_non_dl", []).append(baca("baseline_non_dl"))

    anggota = sorted(p for p in (AKAR / "models").iterdir()
                     if p.is_dir() and (p / "run.py").exists() and p.name != "TEMPLATE"
                     and (a.hanya is None or p.name in a.hanya))
    for m in anggota:
        for s in a.seeds:
            jalankan([sys.executable, str(m / "run.py"), "--seed", str(s)])
            ringkas.setdefault(m.name, []).append(baca(m.name))

    baris = ["| NIM | Model | seed | val_acc | val_macro_f1 | durasi (s) | perangkat |",
             "|---|---|---|---|---|---|---|"]
    bl = AKAR / "results" / "baseline" / "metrics.json"
    if bl.exists() and not a.tanpa_baseline:
        h = json.loads(bl.read_text("utf-8")); mt = h["metrik"]
        baris.append(f"| baseline | mlp dosen | {h['seed']} | {mt['val_acc']:.4f} | "
                     f"{mt['val_macro_f1']:.4f} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")
    for nim, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            baris.append(f"| {nim} | {h.get('model', '')} | {h['seed']} | {mt['val_acc']:.4f} | "
                         f"{mt['val_macro_f1']:.4f} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")

    baris += ["", "## Ringkasan tiga seed (val_macro_f1)", "",
              "| NIM | Model | rata-rata ± sd | n seed |", "|---|---|---|---|"]
    for nim, daftar in ringkas.items():
        f = [h["metrik"]["val_macro_f1"] for h in daftar]
        sd = st.stdev(f) if len(f) > 1 else 0.0
        baris.append(f"| {nim} | {daftar[0].get('model', '')} | {st.mean(f):.4f} ± {sd:.4f} | {len(f)} |")

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + "\n".join(baris) + "\n",
                   encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()