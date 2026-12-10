# Catatan model 123450028

Jalur **Transformer** (encoder kecil atas patch). Penanggung jawab: Donna Maya Puspita (123450028).
Sprint 1: kerangka `run.py` (#16) dan run awal (#17). Sprint 2: backlog #23.

## Temuan Sprint 1 dan penyempurnaan Sprint 2
- Sprint 1: seed 1, patch 7 (18 token), 100 epoch, lr 1e-3: val macro-F1 0,0815, val acc 0,1333, akurasi latih 0,50 (setara tebakan acak).
- Dugaan Sprint 1 yang diuji di Sprint 2: panjang patch, embedding posisi, dropout, epoch dan lr. Tidak ada yang melampaui noise (lihat tabel).
- Koreksi: `X=[N,2,63]` adalah 63 fitur citra spasial-gradien per frame (2 frame aktif), bukan 21 titik x 3 koordinat; panjang patch hanyalah hiperparameter.
- Protokol dibekukan dan tidak diubah; data Sprint 1 dipakai apa adanya; `--final` tidak dijalankan.

## Tabel varian (satu seed, seed 1, validasi P07, n_val=30)
Sumber: `results/123450028/ablation_sprint2.json` (dibuat oleh `models/123450028/ablation_sprint2.py`).

| Varian | Perubahan dari dasar | val macro-F1 | val acc | akurasi latih |
|---|---|---:|---:|---:|
| dasar | patch 7, 100 epoch, lr 1e-3, dropout 0,2, posisi ada | 0,0815 | 0,1333 | 0,50 |
| patch9 | panjang patch 9 (14 token) | 0,0133 | 0,0667 | 0,54 |
| patch21 | panjang patch 21 (6 token) | 0,0424 | 0,1000 | 0,66 |
| tanpa_posisi | tanpa embedding posisi | 0,0533 | 0,0667 | 0,47 |
| tanpa_dropout | dropout 0 | 0,0417 | 0,0667 | 0,82 |
| epoch300_lr3e3 | 300 epoch, lr 3e-3 | 0,0222 | 0,0667 | 0,98 |
| split_acak_S0 | S0: split acak per contoh (latih+val digabung) | 0,0286 | 0,0333 | 0,51 |
| split_acak_S0_ep300 | S0 + 300 epoch, lr 3e-3 | 0,0333 | 0,0333 | 0,99 |
| label_diacak | kontrol: label latih diacak | 0,0133 | 0,0667 | 0,55 |
| label_diacak_ep300 | kontrol label diacak + 300 epoch, lr 3e-3 | 0,0515 | 0,1333 | 0,98 |

## Ablation (>= 2) dan kesimpulan satu kalimat
1. **S1 per partisipan vs S0 acak per contoh** (ablation pembimbing nomor 3). Pada 100 epoch: S1 0,0815 vs S0 0,0286; pada 300 epoch dan lr 3e-3: S1 0,0222 vs S0 0,0333. Kesimpulan: S0 tidak lebih tinggi daripada S1 meski orang yang sama ada di data latih dan model menghafal (akurasi latih 0,99), jadi hambatannya bukan generalisasi antarpartisipan, melainkan tidak adanya hubungan fitur-label yang dapat dipelajari pada susunan sekarang.
2. **Panjang patch 7 vs 9 vs 21.** F1 0,0815 / 0,0133 / 0,0424. Kesimpulan: tidak ada panjang patch yang melampaui noise pada validasi 30 sampel, sehingga panjang patch 7 dipertahankan.
3. **Embedding posisi ada vs tidak.** F1 0,0815 vs 0,0533. Kesimpulan: selisihnya di dalam noise, posisi dipertahankan.
4. **Dropout 0,2 vs 0.** F1 0,0815 vs 0,0417; akurasi latih naik 0,50 menjadi 0,82 tanpa kenaikan validasi. Kesimpulan: dropout tidak menentukan hasil; tanpa dropout hanya menambah hafalan.
5. **Epoch dan lr (100 epoch, 1e-3 vs 300 epoch, 3e-3).** F1 0,0815 vs 0,0222; akurasi latih 0,98 dengan validasi 0,067. Kesimpulan: pelatihan lebih lama hanya menambah hafalan, bukan generalisasi.

## Ablation pembimbing yang tidak dikerjakan dan alasannya
- **C0 badan penuh 64 px vs C1 potongan tangan:** tidak dapat dikerjakan; repo tidak memuat frame mentah 640x480 maupun potongan tangan, `X` hanya 2x63 fitur spasial-gradien (batas data yang sah, sama seperti catatan 123450069).
- **L0 label apa adanya vs L1 geser +3:** diuji lewat diagnostik, bukan lewat pelatihan Transformer. L1 = kondisi k diberi label kondisi k+3 dalam blok tiap partisipan (di skrip tertulis geser -3). LOPO nearest-centroid pada semua kondisi: L0 0,087 sampai 0,113, L1 0,097 sampai 0,120. 1-NN acak 5-lipat: L0 0,067 sampai 0,092, L1 0,083 sampai 0,111. Nilai tertinggi 0,146 (subset sesuai, kisi 49, 1-NN, L1) hanya sekitar 2 galat baku di atas acak dan muncul di antara 24 sel, jadi manfaat geser tidak terbukti. PROTOKOL.md mencatat jarak antar-centroid kelas naik dari 0,0782 menjadi 0,1787 pada geser +3 (keduanya jauh di bawah jarak intra-kelas sekitar 1,22).

## Diagnostik (hasil setara acak)
- Semua varian val macro-F1 <= 0,0815 pada n_val=30 (satu partisipan, P07); selisih antarvarian masih dalam noise.
- **Kontrol label diacak**: akurasi latih 0,55 (100 epoch) dan 0,98 (300 epoch) dengan validasi tetap sekitar acak, jadi akurasi latih tinggi tidak membuktikan ada sinyal yang dipelajari.
- **S0 dengan model yang menghafal** (akurasi latih 0,99) tetap memberi validasi 0,033, tidak lebih baik daripada label diacak (0,133). Pada susunan label dan fitur sekarang tidak ada hubungan yang dapat dipelajari (dugaan: label tidak sejajar dengan jendela, atau fitur tidak informatif).
- Distribusi prediksi runtuh ke satu atau dua kelas (mis. 24 dari 30 prediksi kelas 8 pada konfigurasi dasar).
- Batas: satu seed, validasi satu partisipan, 17 kondisi yang ditandai tidak sesuai belum dikeluarkan.

## Konfigurasi akhir dan hasil
- Konfigurasi akhir: sama dengan `dasar` (patch 7, 100 epoch, lr 1e-3, dropout 0,2, posisi ada); varian lain tidak melampaui noise.
- Karena tetap setara tebakan acak, sesuai PROTOKOL.md dan kartu #23 dijalankan **satu seed (seed 1) + diagnostik**; tiga seed tidak dijalankan.
- `results/123450028/metrics.json` (seed 1): val_acc 0,1333, val_macro_f1 0,0815, n_val 30, n_test 0, data_hash 516bd1cb3a8af011d1e90790c22df16f.
- Belum dikerjakan: ukuran ONNX dan latensi, tiga seed, `--final`.

