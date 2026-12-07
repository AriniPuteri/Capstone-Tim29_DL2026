# Tabel komparasi Sprint 2 — pembanding non-DL sebagai batas bawah (backlog #24)

Sumber protokol `src.protokol.data.muat()`; validasi **sama** `n_train=180`, `n_val=30`; metrik kartu
**F1 per partisipan.** Pada val=1 partisipan `macro-F1 per kelas` = F1 per partisipan val (`val_macro_f1`).  
Pembanding non-DL **alat ukur / batas bawah**, bukan jalur DL. 

## Data yang ada + limits
`X=[N,2,63]` = **2 frame** `citra spasial-gradien`; bukan pose 21×3 / raw 640×480 / potongan tangan.
**C0/C1, L0/L1 +3, S0/S1** pembimbing tidak bisa tanpa protokol + data raw baru + dosen. 
**Sprint 1 apa adanya; no `--final`; `src.common`,`src.protokol`, kerja teman tidak diubah.** 

## Pembanding non-DL konfigurasi akhir + ablation
- **RF + `_fitur_spasial_gradien` + `_fitur_pose_sesungguhnya` kalau pose nyata + RF `class_weight`.** 
- Fitur protokol `[N,2,63]`: `mean`,`s.d.`,`min`,`max`,`frame1`,`frame2`,`Δ`,`|Δ|`,`RMS`. 
- Fitur pose hanya kalau `[N,T,21,3]`: kecepatan + sudut sendi + jarak + dispersi. 
- **Konfigurasi akhir:** `class_weight="balanced"`, `n_estimators=200`. 
- **Ablation** `class_weight` `balanced` vs `none`, satu seed. 

## Konfigurasi akhir non-DL: 3 seed
| seed | F1 per partisipan / val_macro_f1 | val_acc |
|---:|---:|---:|
| 1 | 0.075000 | 0.1 |
| 2 | 0.015385 | 0.066667 |
| 3 | 0.018182 | 0.066667 |
| **mean ± s.d.** | **0.036189 ± 0.033640** | — |

**Ablation `class_weight`, seed 1**
| varian | F1 per partisipan | val_acc | kesimpulan |
|---|---:|---:|---|
| `class_weight=balanced` | **0.075000** | 0.1 | dipilih `balanced` |
| `class_weight=none` | **0.013793** | 0.066667 | `none` tidak membantu |

## Semua jalur DL vs pembanding non-DL pada data validasi yang sama
> DL di `results/<nim>/metrics.json`; belum semua verifikasi 3 seed backlog24; `data_hash`. Jangan mengubah teman. 

| Jalur | NIM | Model | seed | val_acc | F1 per partisipan / val_macro_f1 | data_hash | status backlog24 |
|---|---|---|---:|---:|---:|---|---|
| **non-DL** | baseline_non_dl | RandomForest + statistik | **1+2+3** | — | **0.036189 ± 0.033640** | `ff76f8a...` | 3 seed + ablation; `results/baseline_non_dl`; batas bawah |
| DL | 123450028 | trf | 3 | 0.1 | 0.018182 | `516bd1cb...` | `data_hash` tidak sama `ff76f8a`; 3-seed tidak verifikasi |
| **DL** | 123450069 | tl | 1 | 0.033333 | 0.008696 | `ff76f8a...` | backlog21 setara acak; belum 3 seed; non-DL lebih tinggi |
| DL | 123450111 | rnn | 1 | 0.1 | 0.048148 | `ff76f8a...` | perlu verifikasi backlog24 |
| DL | 123450120 | cnn | 3 | 0.1 | 0.038889 | `516bd1cb...` | `data_hash` tidak sama `ff76f8a`; koordinasi |

## `data_hash`: pilih `MANIFEST`, dua versi konflik dibiarkan
- **Backlog24 match `MANIFEST`.** current recomputed **`ff76f8a64151b9974a3ef9c0a53e3eeb`.**
- `PROTOKOL.md` tertulis `ae2d32d20853f4a7da7879017cde3d1c`. 
- teammate results `516bd1cb3a8af011d1e90790c22df16f`. 
- kamu `ff76f8a...`. 
- `PROTOKOL`, `MANIFEST`, `results/*` teman tidak diubah. 
- Kalau acuan `PROTOKOL`, perlu **dosen + `MANIFEST` sama + re-run semua**. 

## `results/baseline` konflik
`results/baseline` `model=baseline` starter + `run_all`; pembanding non-DL di **`results/baseline_non_dl`.** 
Kalau `results/baseline` wajib, perlu `results/baseline_starter`, `results/baseline_non_dl`, `run_all` + dosen. 
Tidak saya putuskan + tidak menimpa. 
