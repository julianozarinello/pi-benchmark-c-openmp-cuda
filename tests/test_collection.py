"""Verifica a integração da coleta com dados reais de um problema pequeno."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CollectionTests(unittest.TestCase):
    def test_collection_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "measurement"
            command = ["python3", str(ROOT / "tools/collect_results.py"), "--out", str(output),
                       "--terms", "17", "257", "--threads", "1", "2", "--repeats", "2"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (output / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for n in ["17", "257"]:
                current = [r for r in rows if r["terms"] == n]
                self.assertEqual([r["backend"] for r in current], ["serial", "openmp", "openmp"])
                for row in current:
                    ref = float(current[0]["median_s"])
                    median = float(row["median_s"])
                    self.assertAlmostEqual(float(row["speedup"]), ref / median)
                    self.assertAlmostEqual(float(row["time_reduction_pct"]), 100*(1-median/ref))
                    self.assertAlmostEqual(float(row["seconds_saved"]), ref-median)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertFalse(metadata["cuda_measured"])
            self.assertEqual(len(metadata["commands"]), 6)
            self.assertTrue(all(c["returncode"] == 0 for c in metadata["commands"]))
            self.assertEqual(len(list((output / "raw").glob("*.csv"))), 6)
            self.assertIn("CUDA: não medido", (output / "REPORT.md").read_text())
            # Recusa sobrescrever/coalescer experimentos, evitando dados misturados.
            self.assertNotEqual(subprocess.run(command, capture_output=True, timeout=30).returncode, 0)


if __name__ == "__main__":
    unittest.main()
