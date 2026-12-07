# AI_LOG — Tim 29

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-26 | 123450111 | Gemini | verifikasi visual 240 kondisi & pencatatan `data/periksa-isyarat.csv` + `data/CATATAN-SESI.md` (#6) | menyesuaikan rekap per partisipan P01–P08 (223 sesuai, 17 tidak sesuai karena tangan belum terangkat di awal blok) dan sinkronisasi `data_hash` di `data/MANIFEST.json` serta `src/protokol/PROTOKOL.md` |
| 2026-11-26 | 123450111 | Gemini | penyusunan skrip `models/123450111/run.py` berbasis GRU & evaluasi `--seed 1` pada data simulasi serta data primer meja (#18, #19) | menambahkan `sys.path` root repositori untuk mengatasi `ModuleNotFoundError: No module named 'src'`, menyesuaikan mode pemuatan `--sumber` (`simulasi`/`otomatis`) dengan `src.protokol.data.muat()`, serta memverifikasi keluaran `results/123450111/metrics.json` (`n_val: 30`, `model: rnn`, `seed: 1`) |
| 2026-11-30 | 123450111 | Gemini | skrip uji pemuat data simulasi & pemeriksaan pemisahan partisipan untuk balasan revisi (#4) | menyesuaikan path direktori kerja ke repositori tim (`capstone-deep-learning`) dan memverifikasi tidak adanya irisan partisipan antara latih `[0..5]`, validasi `[6]`, dan uji `[7]` |
| 2026-12-07 | 123450111 | Gemini | diagnostik mutu data Sprint 1, pembaruan src/protokol/PROTOKOL.md Sprint 2, & uji pemotong/pemisah (#25) | memperbaiki WinError 32 saat pembersihan file .npz di pengujian dengan with np.load(...), merapikan format poin di PROTOKOL.md, dan memverifikasi diagnostik geser label +3, sidik blok/partisipan, serta pemisahan tanpa irisan |
| 2026-12-07 | 123450111 | Gemini | penyempurnaan opsi ablation RNN (--split, --geser-label, --no-eval), models/123450111/catatan.md, & evaluasi seed=1 (#22) | menambahkan mode uji ablation tanpa menimpa metrics.json dan mencatat 3 varian (cak_contoh+geser 3, partisipan+geser 0, partisipan+geser 3) dengan kesimpulan diagnostik L3 |
