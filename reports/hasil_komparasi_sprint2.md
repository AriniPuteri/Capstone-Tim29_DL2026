# Tabel komparasi Sprint 2 — pembanding non-DL sebagai batas bawah (backlog #24)

Sumber protokol: `src.protokol.data.muat()`. Validasi **sama** `n_val=30`; `n_train=180`.  
Metrik utama kartu: **F1 per partisipan**. Pada protokol val=1 partisipan, `macro-F1 per kelas` =
F1 per partisipan val; kartu tim juga menulis `macro-F1 + simpangan 3 seed`. **`val_macro_f1`.**  
Konfigurasi akhir non-DL `class_weight="balanced"`, `n_estimators=200`, `n_jobs=-1`, `random_state=seed`.  
**Pembanding non-DL = alat ukur / batas bawah**, bukan jalur DL dan tidak harus mengalahi DL.

## Konfigurasi akhir non-DL: 3 seed
| seed | F1 per partisipan / val_macro_f1 | val_acc |
|---:|---:|---:|
| 1 | 0.113333 | 0.133333 |
| 2 | 0.068571 | 0.066667 |
| 3 | 0.055556 | 0.066667 |
| **mean ± s.d.** | **0.079153 ± 0.030307** | — |

**Ablation non-DL (1 seed, `class_weight` `balanced` vs `none`, seed 1):**
| varian | F1 per partisipan / val_macro_f1 | val_acc | kesimpulan |
|---|---:|---:|---|
| `class_weight=balanced` | 0.113333 | 0.133333 | dipilih konfigurasi akhir (mean 3-seed `0.079153`; `none` mean 3-seed `0.054935`, bukan dipakai) |
| `class_weight=none` | 0.142381 | 0.166667 | `none` seed1 lebih baik tapi rata 3-seed `none` tidak terpilih; ablation tercatat |

## Semua jalur DL vs pembanding non-DL pada data validasi yang sama
> Status DL diambil `results/<nim>/metrics.json`; **tidak semua anggota sudah verifikasi 3 seed backlog24**;
> `data_hash` harus disamakan `MANIFEST`. Dua `data_hash` terlihat di `main`. Saya tidak mengubah kerja teman.

| Jalur | NIM | Model | seed | val_acc | val_macro_f1 (F1 per partisipan) | data_hash | status backlog24 |
|---|---|---|---:|---:|---:|---|---|
| **non-DL** | baseline_non_dl | RandomForest + statistik (backlog24) | **1+2+3** | — | **0.079153 ± 0.030307** | `ff76f8a64151b9974a3ef9c0a53e3eeb` | ablation + 3 seed; `results/baseline_non_dl`; batas bawah |
| DL | 123450028 | trf | 3 | 0.1 | 0.018182 | `516bd1cb3a8af011d1e90790c22df16f` | belum verifikasi 3 seed; `data_hash` tidak sama `ff76f8a`. |
| **DL (kamu)** | 123450069 | tl | 1 | 0.033333 | 0.008696 | `ff76f8a64151b9974a3ef9c0a53e3eeb` | backlog21 setara acak; belum 3 seed; pembanding lebih tinggi. |
| DL | 123450111 | rnn | 1 | 0.1 | 0.048148 | `ff76f8a64151b9974a3ef9c0a53e3eeb` | belum verifikasi backlog24 3 seed. |
| DL | 123450120 | cnn | 3 | 0.1 | 0.038889 | `516bd1cb3a8af011d1e90790c22df16f` | `data_hash` tidak sama `ff76f8a`; perlu koordinasi. |

## Catatan `results/baseline` vs `results/baseline_non_dl`
- `results/baseline` di `main` saat ini **starter `src.common.baseline`, `model=baseline`**, bukan pembanding
  non-DL backlog9/24 saya. `run_all.py` memanggil `src.common.baseline` + `results/baseline`. 
- Backlog24 mengizinkan **folder non-DL tim**; kami memakai **`results/baseline_non_dl`.** 
- `results/baseline/f1_per_partisipan.json`, `results/baseline/batas_bawah.md`, `results/baseline/f1...` backlog9
  tetap; tidak di-overwrite. 
- Kalau ingin `results/baseline`, perlu **PR dosen + memisahkan starter `results/baseline_starter` + `run_all`
  salin tabel**; tidak saya putuskan. 

## No `--final`, protokol tidak diubah, `src.common` tidak diubah
Data uji tidak disentuh. Sprint 1 data dipakai apa adanya. **Ukuran ONNX + latensi** belum.
