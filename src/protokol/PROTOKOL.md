# Protokol Evaluasi Tim 29 — Ruang Cerdas 5 Volt

Diisi Penjaga Data & Evaluasi (`123450111` — Zailani Satria), digabung ke `main` lewat *pull request* yang disetujui pembimbing.

## 1. Ringkasan Protokol Sprint 2 (Status Tim: L3)

| Butir | Isi |
|---|---|
| Kasus | Pengenalan angka bahasa isyarat (BISINDO 0–9) |
| Sumber dataset | Meja 5 Volt Ruang Cerdas — Tim 29 (`sesi-20261118-140239` & `sesi-20261118-145349`, 240 kondisi pada data Sprint 1 apa adanya; tanpa pengambilan data ulang) |
| Jenis tugas (`TUGAS`) | `klasifikasi` (10 kelas angka `0..9`, 24 sampel per kelas pada dataset 240 kondisi) |
| Target / label | Kolom `angka` (`0..9`) beserta evaluasi uji geser `+3` kondisi (`np.roll(y, -3)`) dan catatan verifikasi `data/periksa-isyarat.csv` (223 sesuai, 17 tidak sesuai di awal blok) |
| Pemisahan data | Pemisahan per partisipan (*subject-independent split*), seed `2026`; tidak ada partisipan/satuan pemisahan yang muncul di latih dan validasi/uji sekaligus |
| Metrik komparasi | F1-makro / F1 per partisipan (rata-rata ± simpangan baku dari 3 seed pada konfigurasi akhir yang di atas tebakan acak; atau 1 seed + diagnostik bila setara acak), ukuran ONNX (KB), latensi (ms) |
| Praproses & fitur | Jendela aktif dari rekaman kondisi, normalisasi dihitung dari data latih saja |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji (`--final`) | **Dilarang dijalankan di Sprint 2**; `--final` (`P02`/`P08`) tidak disentuh sampai protokol tangan beku |
| `data_hash` acuan Sprint 2 | `ff76f8a64151b9974a3ef9c0a53e3eeb` (acuan seragam seluruh anggota tim di Sprint 2; hash manifest sesi Sprint 1 sebelumnya `ae2d32d20853f4a7da7879017cde3d1c`) |

## 2. Perubahan Protokol dari Sprint 1 ke Sprint 2
- **Status & evaluasi jujur (L3):** Pada data Sprint 1 apa adanya, seluruh jalur berada di sekitar tebakan acak; penyetelan hyperparameter saja tidak memenuhi DoD A Sprint 2.
- **Geser label `+3`:** Pertahankan uji/penggeseran `+3` kondisi sampai diverifikasi ulang (jarak antar-centroid kelas pada label asli `0.0782` vs geser `+3` sebesar `0.1787`, keduanya jauh lebih kecil dari jarak intra-kelas `~1.22`).
- **Sidik blok & partisipan (`P05b`/`P06b`):** `P05b` dan `P06b` tidak digabung; urutan nomor blok pada `label.csv` (`blok` 1..8) tidak berurutan linier dengan indeks `partisipan` (`0..7`) maupun perpindahan sesi (`sesi-20261118-140239` untuk 180 kondisi awal dan `sesi-20261118-145349` untuk 60 kondisi akhir).
- **Batasan privasi & data uji:** Citra wajah hanya untuk keperluan internal tim; dilarang menjalankan `--final` (`P02`/`P08`) sampai protokol tangan beku.
- **Keseragaman `data_hash`:** Seluruh anggota memakai `data_hash` Sprint 2 yang sama (`ff76f8a64151b9974a3ef9c0a53e3eeb`).

