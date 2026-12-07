"""Backlog #21 ablation (Sprint 2) untuk jalur TL kamu, SATU seed per varian.

Dua ablation dari data yang ADA (bukan pilihan C0/C1/C+3/S0 pembimbing, karena raw
potongan tangan / raw frames / protokol geser +3 tidak tersedia di repo + protokol dibekukan):

- **A1** freeze backbone (konfigurasi kerangka Sprint 1) vs fine-tune backbone.
- **A2** pretrained backbone vs scratch (tidak pakai bobot pralatih); backbone beku.

Metrik: `macro-F1` data validasi (kartu: F1 per partisipan; protokol val=pid=6 satu partisipan).
Diagnostik: jalur setara acak? `val_macro_f1 <= 0.11`, `val_acc ~ 0.1`, + metrik latih bila perlu.
Satu seed. Tidak `--final`. `src.common`, `src.protokol` tidak diubah.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common.evaluate import macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import _render_fitur  # noqa: E402  (render fitur numerik; bukan potongan tangan)

SEED = 1
EPOCH = 2
NUM_KELAS = 10


def _train(Gtr, ytr, Gva, *, pretrained: bool, fine_tune: bool, seed: int) -> tuple[float, float, float]:
    import torch
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    torch.manual_seed(seed); np.random.seed(seed)
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_KELAS)
    for p in model.features.parameters():
        p.requires_grad = bool(fine_tune)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-4 if fine_tune else 1e-3, weight_decay=1e-4)

    model.train()
    for _ in range(EPOCH):
        for i in range(0, len(Gtr), 32):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(Gtr[i:i + 32]), ytr[i:i + 32])
            loss.backward(); opt.step()
    # F1 latih vs val + diagnostik
    model.eval()
    with torch.no_grad():
        pred_tr = model(Gtr).argmax(1).numpy()
        pred_val = model(Gva).argmax(1).numpy()
    y_tr = ytr.numpy(); 
    # label val diteruskan terpisah lewat global-ish return; diisi pemanggil
    return macro_f1(y_tr, pred_tr), pred_tr, pred_val  # type: ignore[return-value]


def varian(nama: str, *, pretrained=True, fine_tune=False, seed=SEED) -> dict:
    import torch
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Gtr = torch.tensor(_render_fitur(Xtr)); Gva = torch.tensor(_render_fitur(Xva))
    y_tr = torch.tensor(np.asarray(ytr, dtype=np.int64))
    y_va = np.asarray(yva, dtype=np.int64)

    f1_tr, pred_tr, pred_val = _train(Gtr, y_tr, Gva, pretrained=pretrained, fine_tune=fine_tune, seed=seed)
    f1_val = float(macro_f1(y_va, pred_val))
    acc_val = float((y_va == pred_val).mean())
    return {
        "varian": nama, "seed": seed,
        "pretrained": pretrained, "fine_tune": fine_tune,
        "train_macro_f1": round(f1_tr, 6), "val_macro_f1": round(f1_val, 6), "val_acc": round(acc_val, 6),
        "F1_per_partisipan": round(f1_val, 6),
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
    }


def main() -> None:
    hasil = [
        varian("A1-frozen-pretrained", pretrained=True, fine_tune=False),
        varian("A1-fine-tune-pretrained", pretrained=True, fine_tune=True),
        varian("A2-scratch-frozen", pretrained=False, fine_tune=False),
    ]
    # A1 bandingkan freeze vs fine-tune; A2 pretrained vs scratch (A1-frozen = A2-pretrained, dipakai ulang)
    a1 = [hasil[0], hasil[1]]
    a2 = [hasil[0], hasil[2]]
    out = AKAR / "results" / "123450069" / "ablation_backlog21.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ablation": hasil, "A1_freeze_vs_fine_tune": a1, "A2_pretrained_vs_scratch": a2}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for h in hasil:
        print(h)
    print("->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
