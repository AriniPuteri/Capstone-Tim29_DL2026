# Isyarat Angka BISINDO 0–9 dari Meja Sensor — Tim 29, Deep Learning 2026

Klasifikasi isyarat tangan angka BISINDO (0–9) dari data Meja 5 Volt Ruang Cerdas, membandingkan empat keluarga model deep learning dan satu pembanding non-DL.

## Pertanyaan yang dijawab
Apakah model deep learning dapat mengenali angka isyarat pada partisipan yang belum pernah dilihat, dan apakah lebih baik daripada pembanding non-DL dan tebakan acak (0,10)?

## Data meja yang dipakai
- Sesi: `sesi-20261118-140239` (kondisi 1–180) dan `sesi-20261118-145349` (kondisi 181–240); web `…-ca54` dan `…-6c85`
- 8 partisipan × 30 kondisi = 240 kondisi; label `angka` (10 kelas)
- Pemisahan: per partisipan (geser=0); n_val = 30, n_test = 0 (uji resmi belum dijalankan)
- Data **tidak di-commit**. Minta berkas ke <tim/dosen> atau unduh dari <tautan>, lalu taruh semuanya di folder `data/`:
  `label.csv, periksa-isyarat.csv, imu.csv, daya.csv, lingkungan.csv, aktuator.csv, digital.csv, sesi_meja_tim29.npz`
- **Peringatan:** bila `data/sesi_meja_tim29.npz` tidak ada, kode memakai data simulasi tanpa pesan. Hasilnya bukan data meja.
- `data_hash` di `data/MANIFEST.json` adalah sidik berkas data. `data_hash` di `metrics.json` dihitung dari data ditambah seed pemisahan, jadi nilainya berbeda.

## Protokol
Split per partisipan, metrik val_acc dan val_macro_f1, tiga seed (1, 2, 3). Uji resmi hanya sekali lewat `python models/<nim>/run.py --seed 1 --final` dan tidak dijalankan oleh `run_all.py`. Rincian: `src/protokol/PROTOKOL.md`.

## Jalur yang dibandingkan
Setiap sel berisi val_acc / val_macro_f1.

| Jalur | Pemilik | Seed 1 | Seed 2 | Seed 3 | Rerata ± sb (macro-F1) |
|---|---|---|---|---|---|
| Pembanding non-DL | tim | 0,100 / 0,075 | 0,067 / 0,015 | 0,067 / 0,018 | 0,036 ± 0,034 |
| Transformer (`trf`) | 123450028 | 0,133 / 0,081 | 0,067 / 0,013 | 0,100 / 0,018 | 0,038 ± 0,038 |
| `tl` (MobileNetV2) | 123450069 | 0,033 / 0,009 | 0,100 / 0,019 | 0,100 / 0,018 | 0,015 ± 0,006 |
| RNN (`rnn`) | 123450111 | 0,133 / 0,045 | 0,200 / 0,079 | 0,100 / 0,033 | 0,052 ± 0,024 |
| CNN 1D (`cnn`) | 123450120 | 0,133 / 0,102 | 0,133 / 0,058 | 0,100 / 0,042 | 0,067 ± 0,031 |

MLP dosen (baseline) hanya dijalankan pada seed 1 dengan hasil 0,133 / 0,053, jadi tidak masuk ringkasan tiga seed.

Tabel lengkap otomatis: `reports/hasil_komparasi.md`. **Semua jalur setara tebakan acak** (0,10 untuk 10 kelas) pada 30 contoh validasi. Dengan n_val sekecil itu, satu prediksi benar setara 0,033 dan selisih antar jalur masih berada dalam simpangan baku, jadi tidak bermakna. CNN punya rerata macro-F1 tertinggi, tetapi itu belum bisa dibaca sebagai keunggulan. Hasil ini belum menunjukkan bahwa ada model yang layak dipakai.

## Purwarupa B-min
- Jalur: CNN 1D (`models/123450120/`), artefak `cnn.onnx`, skrip `inferensi.py`
- Ukuran: 9,5 KB (2.170 parameter)
- Latensi satu contoh, CPU laptop: 0,011 ms (median 300 kali; hanya model, belum termasuk pengambilan fitur dari kamera)
- Akurasi 30 contoh validasi: 0,133

| contoh (indeks validasi) | prediksi | label |
|---|---|---|
| 0 | 1 | 1 |
| 7 | 8 | 3 |
| 14 | 0 | 9 |
| 21 | 0 | 6 |
| 29 | 0 | 8 |

Purwarupa ini membuktikan alur ekspor dan inferensi berjalan, bukan bahwa modelnya sudah akurat.

## Batas berlaku data
8 partisipan, satu meja, dua sesi, satu hari perekaman (18 Nov 2026), 30 contoh validasi. Hasil tidak boleh digeneralisasi ke partisipan, perangkat, atau kondisi lain.

## Anggota tim
- Donna Maya Puspita (123450028) — jalur Transformer
- Arini Puteri Elandra (123450069) — jalur `tl`
- Zailani Satria (123450111) — jalur RNN
- Gracia Yoan Eunika Nababan (123450120) — jalur CNN 1D, purwarupa B-min

## Dokumen lain
- [Laporan tim](reports/tim.md)
- [Log penggunaan AI](AI_LOG.md)
- [Kontrak run.py per anggota](models/README.md) (dari starter; ukuran data dan jumlah kelas di sana hanya contoh)

## Cara menjalankan ulang
```
cd <repo-tim-29>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# sesi-20261118-140239 + 145349; web …-ca54 + …-6c85

python -m src.protokol.mutu          # WAJIB: uji geser, 1-NN, (bila ada) mutu crop tangan
python -m pytest -q

# Hanya setelah crop/titik tangan + sinyal di atas acak:
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
```
Windows PowerShell: ganti `source .venv/bin/activate` dengan `.\.venv\Scripts\Activate.ps1`.
Jalur `tl` memakai MobileNetV2 dan butuh RAM bebas beberapa GB.
Waktu jalan pada <mesin>: <mm:ss>.