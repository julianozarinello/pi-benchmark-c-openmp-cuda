"""Testes funcionais sem dependências externas; não impõem metas de desempenho."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BINARY = str(Path(sys.argv[1]).resolve())
CUDA = "--cuda" in sys.argv[2:]
sys.argv[1:] = []


def run(*args):
    return subprocess.run([BINARY, *map(str, args)], capture_output=True,
                          text=True, timeout=60,
                          env={**os.environ, "OMP_NUM_THREADS": "2"})


class BenchmarkTests(unittest.TestCase):
    def rows(self, n, backend="all", repeats=3, threads=2):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.csv"
            result = run("--terms", n, "--repeats", repeats,
                         "--threads", threads, "--backend", backend,
                         "--csv", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open() as stream:
                return list(csv.DictReader(stream))

    def test_series_and_reductions(self):
        # Inclui caudas de bloco, segunda redução e stride do kernel CUDA.
        sizes = [1, 2, 3, 255, 256, 257, 1001, 65537, 1048583]
        for n in sizes:
            with self.subTest(terms=n):
                rows = self.rows(n)
                self.assertEqual([r["backend"] for r in rows],
                                 ["serial", "openmp"] + (["cuda"] if CUDA else []))
                expected = 4 * math.fsum((1 if k % 2 == 0 else -1) / (2*k+1)
                                         for k in range(n))
                for row in rows:
                    pi = float(row["pi"])
                    self.assertAlmostEqual(pi, expected, delta=2e-10)
                    self.assertLessEqual(abs(pi - math.pi), 4/(2*n+1) + 2e-10)
                    self.assertAlmostEqual(float(row["abs_error"]), abs(pi-math.pi))
                    self.assertEqual(int(row["terms"]), n)
                    self.assertEqual(int(row["repeats"]), 3)
                    self.assertGreater(float(row["min_s"]), 0)
                    self.assertLessEqual(float(row["min_s"]), float(row["median_s"]))
                    self.assertLessEqual(float(row["median_s"]), float(row["max_s"]))
                    self.assertAlmostEqual(float(row["speedup"]),
                                           float(rows[0]["median_s"])/float(row["median_s"]))
                    saved = float(rows[0]["median_s"]) - float(row["median_s"])
                    self.assertAlmostEqual(float(row["seconds_saved"]), saved)
                    self.assertAlmostEqual(float(row["time_reduction_pct"]),
                                           100 * saved / float(rows[0]["median_s"]))
                    if row["backend"] == "cuda":
                        self.assertEqual(row["cpu_efficiency"], "")
                    else:
                        self.assertAlmostEqual(float(row["cpu_efficiency"]),
                                               float(row["speedup"]) / int(row["workers"]))
                    if row["backend"] == "cuda":
                        self.assertGreater(float(row["kernel_s"]), 0)
                    else:
                        self.assertEqual(row["kernel_s"], "")

    def test_single_backend_even_repeats(self):
        for backend in ["serial", "openmp"] + (["cuda"] if CUDA else []):
            rows = self.rows(17, backend=backend, repeats=2, threads=1)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["backend"], backend)
            self.assertAlmostEqual(float(row["median_s"]),
                                   (float(row["min_s"])+float(row["max_s"]))/2)
            self.assertEqual(row["speedup"], "1" if backend == "serial" else "")
            for field in ["seconds_saved", "time_reduction_pct"]:
                self.assertEqual(row[field], "0" if backend == "serial" else "")
            if backend != "cuda":
                self.assertEqual(row["workers"], "1")

    def test_invalid_arguments(self):
        for args in [("--terms", "0"), ("--terms", "-1"), ("--terms", "1.5"),
                     ("--terms", "1000000000001"), ("--terms", "18446744073709551616"),
                     ("--terms", ""), ("--terms", " 2"), ("--repeats", "1001"),
                     ("--repeats", "0"), ("--threads", "0"), ("--threads", "65537"),
                     ("--backend", "other"), ("--unknown", "x"), ("--terms",)]:
            with self.subTest(args=args):
                self.assertEqual(run(*args).returncode, 2)
        if not CUDA:
            self.assertEqual(run("--backend", "cuda").returncode, 2)

    def test_output_failure_and_help(self):
        self.assertEqual(run("--help").returncode, 0)
        with tempfile.TemporaryDirectory() as directory:
            result = run("--terms", "1", "--csv", Path(directory)/"missing"/"file.csv")
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
