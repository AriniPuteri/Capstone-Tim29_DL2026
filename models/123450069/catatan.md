# Catatan model 123450069

Jalur **TL (MobileNetV2)**. Sprint 1 kerangka `run.py` + backlog #15; Sprint 2 backlog #21.
Penanggungjawab jalur TL: Arini Puteri Elandra (123450069).

## Koreksi temuan Sprint 1
- Kerangka Sprint 1 `render-pose` saya **salah**; protokol kasus ini `X=[N,2,63]`, bukan pose
  21×3. **Fitur per frame = 63 `citra spasial-gradien`; 2 frame aktif per kondisi.** 
- Backlog #14 menyebut **21 titik + potongan tangan**, tapi protokol + data meja **tidak menyediakan**
  potongan tangan / pose / raw 640×480. `pemotong_jendela` `win_crop` belum dikeluarkan `muat()`.
- `run.py` di-Sprint2 memakai `_render_fitur` (render numeric→citra), **bukan** render pose.
- Sprint1 angka seed1 F1-per-partisipan `0.039234` dari kerangka salah; pembanding non-DL
  `f1_per_partisipan_val 0.107143`; Sprint1 F1 per partisipan **tidak mengalahi pembanding**.
- Protokol **dibekukan**, tidak diubah; `src.common` tidak diubah; data Sprint 1 dipakai apa adanya.

## Alasan optimizer
**Adam.** MobileNet pralatih backbone + kepala klasifikasi baru. `lr=1e-3`, `weight_decay=1e-4`
regularisasi; backbone **frozen** kerangka; `lr=1e-4` bila fine-tune. Alasan Adam: belajar cepat
kepala baru pada data kecil (180 latih) di CPU; `lr` lebih kecil bila backbone dibuka agar tak rusak
bobot pralatih. (Tiga seed akhir Sprint2/3; di Sprint2 ablation satu seed.)

## Regularisasi
- `weight_decay` Adam `1e-4`. 
- **Freezing backbone** MobileNet `features.requires_grad=False`; hanya `classifier`. 
- Tidak menambah augmentasi (data tidak diambil ulang; protokol praproses sama). 

## Pencarian hyperparameter (tabel)
Kerangka + ablation backlog #21; belum tuning serius (itu Sprint 2 penuh; jangan `--final`).

| Konfigurasi | Perubahan | val macro-F1 | val acc | Catatan |
|---|---|---:|---:|---|
| Sprint1 kerangka | render salah, frozen pretrained, epoch2, lr1e-3 | ~0.039 (invalid render) | — | koreksi Sprint2 |
| final seed1 `run.py` | `_render_fitur`, frozen pretrained, epoch2, lr1e-3 | **0.008696** | 0.0333 | `metrics.json`; setara acak |
| A1-frozen | = final | 0.008696 | 0.0333 | `ablation_backlog21.json` |
| A1-fine-tune | + unfreeze backbone, lr1e-4 | **0.018182** | 0.1 | tidak mengalahi |
| A2-scratch | pretrained=False, frozen, epoch2, lr1e-3 | **0.018182** | 0.1 | tidak mengalahi |

## Ablation (>= 2) — backlog #21
Sumber metrik: `results/123450069/ablation_backlog21.json`. Satu seed (`seed=1`). `macro-F1`
(= F1 per partisipan val di protokol val=pid=6). Minimal dua ablation tercatat. **Kesimpulan
dipilih satu kalimat per ablation.**

Pilihan ablation saya (**bukan** C0/C1, L0/L1(+3), S0/S1 pembimbing karena data tidak cukup):

| Ablation | Varian | val macro-F1 var1 | val macro-F1 var2 | Kesimpulan satu kalimat |
|---|---|---:|---:|---|
| **A1 Freeze backbone vs fine-tune** | A1-frozen-pretrained (C-kerangka) | **0.008696** | **0.018182** (A1-fine-tune) | Fine-tune memberi peningkatan kecil di seed ini, tetapi keduanya setara acak dan tidak mengalahi pembanding; pilih varian lebih baik sementara, belum klaim model. |
| **A2 Pretrained vs scratch** | A2-pretrained (=A1-frozen) vs A2-scratch-frozen | **0.008696** | **0.018182** (A2-scratch) | Tanpa bukti pretrained membantu di protokol ini karena keduanya setara acak; pretrained dihentikan klaimnya. |

**Ablation pembimbing yang terpaksa dilewati + alasan data:**
- **C0 3 bingkai badan atas 64×64 vs C1 potongan tangan/heatmap pralatih resolusi lebih tinggi; C1 wajib
  sebelum klaim model:** tidak bisa; **tidak ada raw frames 640×480, tidak ada potongan tangan** di repo;
  `X` hanya 2×63 fitur spasial-gradien; sumber raw `tim29_web-*.tar` tidak disertakan. 
- **L0 k↔k vs L1 k↔k+3 (+3, 10,5–14 s); koreksi protokol:** tidak bisa; **tidak ada raw frames/window
  asli + protokol `muat()` dibekukan**; satu ablation `L2` sama tidak bisa. 
- **S0 acak per contoh vs S1 per partisipan / LOO:** tidak bisa; `muat()` sudah S1 per partisipan; S0
  menipu + butuh ubah protokol + re-split; **split acak per contoh tidak membuktikan pada data ini.** 

## Hasil 3 seed konfigurasi akhir + diagnostik (backlog #21)
- **Konfigurasi akhir:** kerangka `tl` MobileNetV2, `_render_fitur`, backbone frozen, `epoch=2`,
  `lr=1e-3`, `wd=1e-4`, `render`, seed dari `--seed`. 
- **Tidak** dijalankan tiga seed akhir. 
- **Bukti hasil setara acak:** `val_macro_f1` ablation max `0.018182`, `val_acc` max `0.1`; ambang
  acak ~`0.1`, F1-acak ~`0.01–0.11`; kedua ablation tidak di atas tebakan acak pada protokol benar;
  `train_macro_f1` hanya `0.018–0.043`, `val_macro_f1` `0.0087–0.018`. 
- Berdasarkan backlog **bila tetap setara acak, cukup satu seed + diagnostiknya.** 
- `results/123450069/metrics.json`: seed **1**; `val_macro_f1` **0.008696**; `val_acc` `0.033333`;
  `F1_per_partisipan` `0.008696`; `n_val=30`; `n_train=180`; `model=tl`; `data_hash`
  `ff76f8a64151b9974a3ef9c0a53e3eeb` == `src.common.manifest.data_hash` + `MANIFEST`. 
- **Pembanding non-DL** (`results/baseline`, backlog #9): `f1_per_partisipan_val 0.107143`; pembanding
  melebihi jalur TL seed1 ini; perbandingan resmi Sprint2 pada data uji sama sprint lanjut. 
- **Batas data (sah):** Sprint 1 data `240` kondisi total; `train 180`, `val 30`, `test 30`;
  per kondisi `2` frame aktif + `63` fitur spasial-gradien; **tidak ada potongan tangan / raw frames**;
  data tidak diambil ulang. Bila data tidak cukup, tunjukkan bukti + tulis batas. 
- **Batas evaluasi:** `src.common.evaluate` `macro-F1 per kelas`; pada val=1 partisipan sama dengan
  F1 per partisipan val; kartu `macro-F1 rata-rata + simpangan 3 seed`, `ukuran ONNX`, `latensi` —
  **ONNX + latensi belum**; **3 seed belum**; **`--final` tidak**. 
- **Riwayat `data_hash`:** `main` lain `results` `516bd1cb...` + `data/MANIFEST` tim; kamu `results`
  kini `ff76f8a...`; `PROTOKOL.md` frozen `ae2d32...`. Koordinasi `run_all.py` + `Periksa artefak`;
  jangan commit hasil teman. 
- **PR** `123450069/backlog-21`. 
