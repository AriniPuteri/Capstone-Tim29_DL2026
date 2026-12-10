# Catatan Eksperimen & Ablation RNN (`123450111` — Zailani Satria)

## 1. Konteks Sprint 2 (Status Tim: L3)
Pada data Sprint 1 apa adanya (`sesi_meja_tim29.npz`, 240 kondisi, 10 kelas BISINDO 0–9), performa jalur RNN (`GRUClassifierNumPy`) berada di sekitar tebakan acak (`val_acc` ~0,067–0,133; `val_macro_f1` ~0,045–0,051). Sesuai aturan DoD `#22` pada status **L3**, karena hasil tetap setara tebakan acak pada protokol pemisahan per partisipan dan geser `+3`, konfigurasi akhir dijalankan pada **1 seed (`seed=1`)** beserta diagnostiknya tanpa menyentuh `--final`.

## 2. Tabel Ablation & Metrik (`seed=1`, `otomatis`, 25 epoch)

| Varian | Skema Split | Geser Label | `val_acc` | `val_macro_f1` | Durasi (s) | Kesimpulan Singkat |
|---|---|---|---|---|---|---|
| `V1_acak_geser3` | `acak_contoh` | `+3` | `0.066667` | `0.050794` | `0.1213` | Pembagian acak per contoh dengan label geser `+3` tetap menghasilkan akurasi dan F1-makro setara tebakan acak pada data Sprint 1 apa adanya. |
| `V2_partisipan_geser0` | `partisipan` | `0` | `0.133333` | `0.045455` | `0.1184` | Evaluasi per partisipan tanpa geser label menunjukkan sedikit kenaikan akurasi mentah tetapi F1-makro tetap sangat rendah akibat dominasi kelas/tumpang tindih fitur. |
| `V3_partisipan_geser3` (Akhir) | `partisipan` | `+3` | `0.100000` | `0.048148` | `0.1278` | Pada protokol per partisipan dengan geser `+3` yang dipertahankan, RNN tetap setara tebakan acak sehingga cukup 1 seed (`seed=1`) beserta diagnostik batas sinyal data. |

## 3. Diagnostik & Batasan
- Sinyal pembeda antar-kelas pada representasi fitur Sprint 1 lemah (jarak antar-centroid kelas jauh lebih kecil daripada jarak intra-kelas), sehingga penyetelan model saja tidak menaikkan performa melampaui tebakan acak.
- Evaluasi data uji akhir (`--final`) tidak dijalankan di Sprint 2.
