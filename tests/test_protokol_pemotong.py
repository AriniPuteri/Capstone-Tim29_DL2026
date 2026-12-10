import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.common import split
from src.protokol.pemotong_jendela import (
    FRAME_DIBUANG,
    PANJANG_JENDELA,
    TOTAL_FRAME_MENTAH,
    buat_sesi_simulasi,
    potong_jendela_kondisi,
)


class TestProtokolPemotong(unittest.TestCase):
    def test_potong_jendela_dan_cermin_tangan_kiri(self):
        frames = np.zeros((TOTAL_FRAME_MENTAH, 21, 3), dtype=np.float32)
        frames[:, :, 0] = 0.25
        frames[FRAME_DIBUANG : FRAME_DIBUANG + PANJANG_JENDELA, :, 1] = 0.75

        win_kanan, _ = potong_jendela_kondisi(frames, adalah_tangan_kiri=False)
        self.assertEqual(win_kanan.shape, (PANJANG_JENDELA, 21, 3))
        self.assertTrue(np.allclose(win_kanan[:, :, 1], 0.75))
        self.assertTrue(np.allclose(win_kanan[:, :, 0], 0.25))

        win_kiri, _ = potong_jendela_kondisi(frames, adalah_tangan_kiri=True)
        self.assertEqual(win_kiri.shape, (PANJANG_JENDELA, 21, 3))
        self.assertTrue(np.allclose(win_kiri[:, :, 0], 0.75))

    def test_pemisahan_partisipan_tanpa_irisan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            berkas = buat_sesi_simulasi(
                Path(tmpdir) / "sim",
                jumlah_partisipan=8,
                jumlah_kelas=10,
                ulangan=3,
                seed=split.SEED_SPLIT,
            )
            with np.load(berkas) as d:
                pid = d["partisipan"]

            p_latih = set(np.unique(pid[pid <= 5]).tolist())
            p_val = set(np.unique(pid[pid == 6]).tolist())
            p_uji = set(np.unique(pid[pid == 7]).tolist())

            self.assertTrue(p_latih.isdisjoint(p_val))
            self.assertTrue(p_latih.isdisjoint(p_uji))
            self.assertTrue(p_val.isdisjoint(p_uji))

    def test_split_indeks_beku_tanpa_irisan(self):
        idx_tr, idx_va = split.indeks(180, porsi_val=0.1, seed=split.SEED_SPLIT)
        self.assertTrue(set(idx_tr.tolist()).isdisjoint(set(idx_va.tolist())))
        self.assertEqual(len(idx_tr) + len(idx_va), 180)


if __name__ == "__main__":
    unittest.main()
