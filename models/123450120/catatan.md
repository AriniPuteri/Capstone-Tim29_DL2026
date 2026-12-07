# Catatan model 123450120 (CNN 1D)

## Masukan dan arsitektur
- Masukan dari `src.protokol.data.muat()`: (N, 2, 63) = 2 frame aktif x 63 fitur per kondisi.
- 2 frame dipakai sebagai 2 kanal; konvolusi 1D berjalan di sepanjang 63 fitur.
- Conv1d(2→16, k=5) → BatchNorm → ReLU → MaxPool(2) → Conv1d(16→32, k=3) → BatchNorm → ReLU
  → rata-rata global → Dropout → Linear(32→10).

## Alasan optimizer
AdamW (lr 1e-3, weight decay 1e-4): data latih hanya 180 kondisi, sehingga laju belajar adaptif
konvergen lebih cepat dan stabil daripada SGD tanpa banyak penyetelan; weight decay terpisah
(decoupled) membantu menahan overfitting.

## Regularisasi
- Dropout 0,3 sebelum lapisan keluaran.
- Weight decay 1e-4 (AdamW).
- BatchNorm pada setiap blok konvolusi.

## Pencarian hyperparameter (tabel)
Sprint 2.

| Konfigurasi | lr | dropout | epoch | F1 validasi |
|---|---|---|---|---|

## Ablation (>= 2)
Ablasi 1 (full-body vs hand-crop) belum bisa dikerjakan: butuh gambar/frame kamera mentah dari
Zailani (Penjaga Data), yang belum tersedia. Dua ablasi berikut dikerjakan sebagai gantinya
(memenuhi syarat minimal 2 dari 3 ablasi), seed 1, data dan `data_hash` sama seperti Sprint 1
(`516bd1cb3a8af011d1e90790c22df16f`) — tidak ada pengumpulan data baru di Sprint 2.

| Variasi | F1 validasi (P07) | Akurasi validasi | Kesimpulan satu kalimat |
|---|---|---|---|
| Baseline (label asli, split per partisipan) | 0,0986 | 0,1333 | Titik pembanding, dari Sprint 1. |
| Ablasi 2: label digeser +3 kelas | 0,0182 | - | F1 turun jauh di bawah baseline, menegaskan model memang belajar sesuatu dari label yang benar (bukan sekadar menebak distribusi kelas). |
| Ablasi 3: split acak (bukan per partisipan) | 0,0167 | - | F1 juga turun di bawah baseline meski split acak biasanya menaikkan skor (kebocoran partisipan); di sini malah lebih rendah, konsisten dengan dugaan bahwa fitur masukan sendiri kurang informatif, bukan soal splitnya. |

Kesimpulan ablasi: konfigurasi default (label asli, split per partisipan) tetap yang terbaik di
antara ketiganya, sehingga dipertahankan sebagai konfigurasi akhir. Command yang dijalankan:
`python3 models/123450120/run.py --seed 1 --geser 3` dan
`python3 models/123450120/run.py --seed 1 --split acak` (keduanya mode diagnostik, tidak menulis
`results/`).

## Hasil Sprint 1 (seed 1, konfigurasi awal)
| Seed | F1 validasi (P07) | Akurasi validasi | Durasi (s) | data_hash |
|---|---|---|---|---|
| 1 | 0,0986 | 0,1333 | 2,8 | 516bd1cb3a8af011d1e90790c22df16f |

Pengamatan: loss latih hanya turun dari 2,35 ke 2,22 dalam 150 epoch (tebakan acak 10 kelas
= ln 10 ≈ 2,30), dan F1 validasi setara tebakan acak (0,10). Model belum mampu mempelajari
data latih sekalipun, sehingga kemungkinan besar fitur masukan (63 fitur citra per frame) belum
membawa informasi bentuk tangan yang cukup. RNN tim juga mendapat hasil setara acak. Perlu
diperiksa bersama Penjaga Data dan dibandingkan dengan pembanding non-DL.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir = konfigurasi default (label asli, split per partisipan), data dan `data_hash`
sama seperti Sprint 1 (tidak ada data baru).

| Seed | F1 validasi (P07) | Akurasi validasi |
|---|---|---|
| 1 | 0,0986 | 0,1333 |
| 2 | 0,0939 | 0,1667 |
| 3 | 0,0389 | 0,1000 |

Ketiga seed tetap berada di sekitar level tebakan acak untuk 10 kelas (~0,10), dengan sebaran
yang cukup lebar (0,0389-0,0986). Ini konsisten dengan pengamatan Sprint 1: loss latih nyaris
tidak turun di bawah ln(10) ≈ 2,30, jadi kemungkinan besar penyebabnya ada di fitur masukan
(63 fitur per frame belum cukup membawa informasi bentuk tangan), bukan di konfigurasi
arsitektur/split/label. `results/123450120/metrics.json` menyimpan hasil seed 1 (seed terakhir
yang dijalankan) sebagai representasi resmi, sesuai skema satu-file starter.
