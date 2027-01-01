import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sample


class SamplingTests(unittest.TestCase):
    def test_gather_with_idle_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["sample.py", "--ckpt", "unused", "--output-dir", tmp]
            args += ["--num-fid-samples", "5", "--no-save-images"]

            def fake_batch(batch_size, **kwargs):
                return np.full((batch_size, 2, 2, 3), rank, dtype=np.uint8)

            # Run rank 0 last so it can gather the other ranks' files.
            for rank in (1, 2, 3, 0):
                with (
                    patch.object(sys, "argv", args),
                    patch.object(sample, "setup_distributed", return_value=(rank, 4, 0)),
                    patch.object(sample.dist, "barrier") as barrier,
                    patch.object(sample, "load_model"),
                    patch.object(sample, "load_vae", return_value=(None, 1, 0)),
                    patch.object(sample, "torch"),
                    patch.object(sample, "sample_batch", fake_batch),
                ):
                    sample.main()
                    self.assertEqual(barrier.call_count, 2)

            with np.load(Path(tmp) / "samples_5.npz") as result:
                self.assertEqual(result["arr_0"][:, 0, 0, 0].tolist(), [0, 0, 1, 1, 2])
