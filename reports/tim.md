# Laporan tim — Tim 29 (BISINDO 0–9)

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
dan `reports/hasil_komparasi_sprint2.md`. Fakta (angka dari berkas hasil) dipisahkan dari
interpretasi; dugaan ditandai **(dugaan)**.

## Ringkasan
Kasus: pengenalan angka BISINDO 0–9 dari kamera meja, dibandingkan pada jalur CNN, TL, RNN,
dan Transformer, dengan pembanding non-DL (Random Forest).

**Temuan Sprint 2:** pada data Sprint 1 apa adanya, semua jalur DL, pembanding non-DL, dan semua
variasi ablation yang dicoba berada di sekitar tebakan acak (F1 ≤ 0,10 pada 30 contoh validasi),
sehingga data ini belum menjawab pertanyaan kasus; laporan ini mencatat di mana sinyal hilang,
bukan model mana yang terbaik.

## Protokol
- **Split beku:** latih P01–P05 (`n_train` = 180), validasi P07 (`n_val` = 30), uji P08 tidak
  disentuh (`--final` tidak dijalankan). Normalisasi dari data latih saja.
- **Data yang tersedia:** `X` = [N, 2, 63], dua bingkai berisi "citra spasial-gradien". Data
  bukan pose 21×3, bukan bingkai 640×480 mentah, dan bukan potongan tangan.
- **Metrik:** F1-makro validasi (pada satu partisipan validasi nilainya sama dengan F1 per
  partisipan) dan akurasi validasi.
- **Seed:** 3 seed dijalankan untuk pembanding non-DL dan jalur CNN; jalur TL, RNN, dan
  ablation Transformer memakai 1 seed karena F1 belum di atas acak (aturan L3). Tiga seed
  tidak dipakai untuk memilih model.
- **Mengapa Sprint 1 tidak menghasilkan sinyal:** fakta dari catatan pembimbing: jari hanya beberapa
  piksel pada citra badan 64 px, kamera sekitar 1 fps, dan contoh latih sedikit. Penyebab pastinya
  tetap dugaan karena bingkai mentah tidak tersedia untuk diuji.
- **Koreksi label dan partisipan:** geser +3 kondisi dan identitas partisipan (P05b/P06b) dari
  catatan pembimbing. Diagnostik jalur Transformer menguji geser −8…+8 dengan 1-NN pada
  pid ≤ 6: akurasi 0,05–0,13, tidak ada geser yang menonjol
  (`results/123450028/diagnostik_geser.json`).
- **`data_hash`:** pada `metrics.json` terdapat dua nilai: `516bd1cb3a8af011d1e90790c22df16f`
  (hasil jalur Transformer, CNN; PR #24 menyeragamkan metrics TL dan RNN ke nilai ini) dan
  `ff76f8a64151b9974a3ef9c0a53e3eeb` (pembanding non-DL, dihitung Arini dari `MANIFEST`).
  `PROTOKOL.md` mencatat nilai lain. Di laptop Donna, seluruh berkas `data/` berakhiran LF dan hash
  yang dihitung ulang adalah `516bd1cb…`. Penyebab perbedaan pada laptop lain belum dikonfirmasi;
  ini batas reproduksi yang harus dibereskan sebelum uji final.

## Hasil
Fakta. Validasi P07, n = 30; peluang acak 10 kelas = 0,10 (dengan n = 30, derau sampling besar).

| Jalur | NIM | Model | Seed | val_acc | val_macro_f1 |
|---|---|---|---|---:|---:|
| Non-DL (batas bawah) | – | RandomForest + statistik | 1, 2, 3 | 0,0778 ± 0,0192 | 0,0362 ± 0,0336 |
| CNN | 123450120 | CNN 1D | 1, 2, 3 | 0,1333 ± 0,0333 | 0,0771 ± 0,0332 |
| Transformer | 123450028 | trf | 1 (ablation); 3 (`metrics.json`) | 0,1333 (seed 1) | 0,0815 (seed 1); 0,0182 (seed 3) |
| RNN | 123450111 | GRU (NumPy) | 1 | 0,1000 | 0,0481 |
| TL | 123450069 | MobileNetV2 | 1 | 0,0333 | 0,0087 |

Catatan pembacaan:
- Nilai CNN dihitung dari tiga seed pada `models/123450120/catatan.md` (0,0986 / 0,0939 / 0,0389).
  Gracia mencatat bahwa `results/123450120/metrics.json` menyimpan seed 1, sedangkan tabel
  `reports/hasil_komparasi_sprint2.md` menampilkan seed 3 (0,0389). Ketidaksamaan ini belum
  diseragamkan.
- Baris Transformer: `metrics.json` memuat seed terakhir yang dijalankan (seed 3); seed 1 adalah
  varian "dasar" pada tabel ablation di bawah.
- Sebaran antar seed (CNN 0,039–0,099; Transformer 0,018–0,082) sebanding dengan selisih antar
  jalur, jadi perbedaan antar jalur tidak dapat ditafsirkan sebagai kualitas model.
- Akurasi non-DL dihitung dari ketiga seed (0,1; 0,0667; 0,0667).

**Ablation jalur Transformer (1 seed, validasi P07):**

| Varian | F1-makro | Akurasi val | Akurasi latih |
|---|---:|---:|---:|
| dasar | 0,0815 | 0,1333 | 0,50 |
| patch 9 | 0,0133 | 0,0667 | 0,54 |
| patch 21 | 0,0424 | 0,1000 | 0,66 |
| tanpa posisi | 0,0533 | 0,0667 | 0,47 |
| tanpa dropout | 0,0417 | 0,0667 | 0,82 |
| epoch 300, lr 3e-3 | 0,0222 | 0,0667 | 0,98 |
| split acak per contoh (S0) | 0,0286 | 0,0333 | 0,51 |
| label diacak | 0,0133 | 0,0667 | 0,55 |

**Ablation jalur lain (1 seed):**

| Jalur | Variasi | F1-makro | Akurasi val | Kesimpulan |
|---|---|---:|---:|---|
| TL | backbone dibekukan (konfigurasi akhir) | 0,0087 | 0,0333 | setara acak |
| TL | fine-tune backbone, lr 1e-4 | 0,0182 | 0,1000 | naik sedikit, tetap setara acak |
| TL | tanpa pralatih (scratch) | 0,0182 | 0,1000 | pralatih tidak terbukti membantu |
| RNN | split acak per contoh, geser +3 | 0,0508 | 0,0667 | setara acak |
| RNN | split per partisipan, geser 0 | 0,0455 | 0,1333 | setara acak |
| RNN | split per partisipan, geser +3 (akhir) | 0,0481 | 0,1000 | setara acak |
| CNN | label asli, split per partisipan | 0,0986 | 0,1333 | titik pembanding |
| CNN | label digeser +3 | 0,0182 | – | lebih rendah dari titik pembanding |
| CNN | split acak per contoh | 0,0167 | – | lebih rendah dari titik pembanding |
| Non-DL | `class_weight` balanced vs none | 0,0750 vs 0,0138 | 0,1 vs 0,0667 | `balanced` dipilih |

**Tidak dikerjakan:** badan penuh vs potongan tangan (C0/C1): data tidak memuat bingkai mentah
atau potongan tangan, dan protokol dibekukan. Tabel 1-NN/L0–L1 pada jalur Transformer tersedia
di `models/123450028/catatan.md` dan `results/123450028/diagnostik_geser.json`.

**Analisis kesalahan per kelas:** tidak dilakukan pada tingkat tim. Pada jalur Transformer,
prediksi runtuh ke 1–2 kelas sehingga matriks kekeliruan tidak informatif.

## Analisis
**Fakta eksperimen:** tidak ada varian atau jalur yang konsisten di atas peluang acak; model
Transformer menghafal data latih (akurasi latih sampai 0,98) tetapi akurasi validasi tidak naik;
label diacak tidak lebih buruk daripada label asli; split acak per contoh yang bocor antar
partisipan juga tetap ≈ acak; pembanding non-DL tidak lebih baik secara berarti.

**Catatan kehati-hatian:** `models/123450120/catatan.md` menyimpulkan bahwa penurunan F1 pada
label digeser +3 "menegaskan model belajar dari label yang benar". Kami tidak membawa
kesimpulan itu ke laporan tim: selisih 0,02 vs 0,10 pada 30 contoh masih berada dalam sebaran
antar seed (0,039–0,099), dan kurva latih CNN nyaris tidak turun dari ln 10 (menandakan model
belum belajar). Jadi hasil label-geser tidak dapat dipakai sebagai bukti.

**Interpretasi:** bila menghafal pun tidak membantu bahkan ketika contoh dari partisipan yang
sama muncul di latih dan validasi, hubungan antara fitur dan label pada data ini sangat lemah.

**Dugaan:** fitur citra spasial-gradien 2 bingkai mungkin tidak memuat bentuk jari, atau
sinyalnya tertutup oleh perbedaan antar-partisipan dan pencahayaan. Dugaan ini belum diuji karena
potongan tangan tidak tersedia.

## Rekomendasi
- **Belum layak.** Tidak ada jalur yang boleh dipilih sebagai model akhir, dan tidak ada klaim
  "jalur X terbaik" dari F1 sekitar 0,1 pada 30 contoh.
- **Syarat sebelum uji `--final`:** F1 validasi konsisten di atas acak pada beberapa seed setelah
  ada potongan tangan atau titik tangan; `data_hash` seragam di semua `metrics.json`.
- **Privasi:** bingkai wajah tidak dibagikan di luar tim; hanya fitur turunan yang masuk repo.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Donna Maya Puspita | 123450028 | Transformer | Koordinator (#29) | Protokol, Hasil Transformer, Analisis, Rekomendasi |
| Arini Puteri Elandra | 123450069 | TL | Analis utama, integrator; pembanding non-DL (#24) | Tabel komparasi `hasil_komparasi_sprint2.md` |
| Zailani Satria | 123450111 | RNN | Penjaga data (#25) | Diagnostik data dan `PROTOKOL.md` |
| Gracia Yoan Eunika Nababan | 123450120 | CNN | Reproduksi, purwarupa B-min (#27) | Purwarupa B-min |

Komponen yang tidak tersedia: bingkai mentah dan potongan tangan; dampaknya ablation C0/C1 tidak
dapat dikerjakan dan pertanyaan kasus belum terjawab.

## Purwarupa B-min (kartu #27)
Jalur terpilih: CNN 1D (`models/123450120/`), artefak `models/123450120/cnn.onnx`, skrip
`models/123450120/inferensi.py`.

- Ukuran berkas: **9,5 KB**.
- Latensi satu contoh di CPU laptop: **0,011 ms** (median 300 kali; hanya model, belum termasuk
  pengambilan fitur dari kamera).
- Alasan pemilihan: F1 validasi seed 1 tertinggi di antara jalur yang tercatat pada
  `reports/hasil_komparasi_sprint2.md` (0,0986), dan modelnya kecil (2.170 parameter) sehingga ukuran
  dan latensinya kecil.
- Batas klaim: semua jalur masih setara tebakan acak. Akurasi pada 30 contoh validasi 0,1333, jadi
  artefak ini membuktikan alur ekspor dan inferensi berjalan, bukan bahwa model sudah layak dipakai.

Contoh inferensi (data validasi):

| contoh (indeks validasi) | prediksi | label |
|---|---|---|
| 0 | 1 | 1 |
| 7 | 8 | 3 |
| 14 | 0 | 9 |
| 21 | 0 | 6 |
| 29 | 0 | 8 |