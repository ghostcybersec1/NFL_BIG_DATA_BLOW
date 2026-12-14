import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from inference_pipeline.assess import assess
from batch.assess_csv import run as batch_assess


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.artifact = {
            "schema_version": 1,
            "service_mode": "reference_and_diagnostics_only",
            "limitation": "descriptive only",
            "positions": {
                pos: {
                    "reference_pressure_rate": .1,
                    "reference_ci95_player_bootstrap": [.08, .12],
                    "rookies_with_50_snaps": 10,
                    "mirror_speed_quantiles": [1, 2, 3, 4, 5],
                    "mirror_stop_quantiles": [0, .1, .2, .3, .4],
                } for pos in ["C", "G", "T"]
            },
        }
        self.frames = [{"time_ms": i * 100, "speed": 3.0} for i in range(30)]

    def test_assessment_is_descriptive_and_has_population_reference(self):
        result = assess("G", self.frames, self.artifact)
        self.assertEqual(result["drill"]["frames"], 30)
        self.assertAlmostEqual(result["drill"]["p90_speed_source_unit"], 3)
        self.assertEqual(result["drill"]["approx_p90_speed_percentile"], 50)
        self.assertEqual(result["position_reference"]["rookie_pressure_rate"], .1)
        self.assertNotIn("player_prediction", result)

    def test_rejects_bad_sampling_and_speed(self):
        bad = self.frames.copy()
        bad[10] = {"time_ms": 900, "speed": 3.0}
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            assess("G", bad, self.artifact)
        bad = self.frames.copy()
        bad[10] = {"time_ms": 1000, "speed": 31}
        with self.assertRaisesRegex(ValueError, "speed must"):
            assess("G", bad, self.artifact)

    def test_batch_and_direct_assessment_agree(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "drill.csv"
            target = Path(directory) / "summary.json"
            pd.DataFrame([{"prospect_id": "test", "position": "G", **frame}
                          for frame in self.frames]).to_csv(source, index=False)
            with patch("inference_pipeline.assess.load_reference", return_value=self.artifact):
                result = batch_assess(source, target)[0]
            self.assertTrue(target.is_file())
            self.assertEqual(result["drill"], assess("G", self.frames, self.artifact)["drill"])


if __name__ == "__main__":
    unittest.main()
