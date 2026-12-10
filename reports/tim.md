# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.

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
