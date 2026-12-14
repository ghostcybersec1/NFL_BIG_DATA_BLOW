import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from feature_pipeline.feature_engineering import build_features
from feature_pipeline.quality import quality_gate
from feature_pipeline.load import resolve_data_dir
from feature_pipeline.schema import REQUIRED


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.frames = {
            "players": pd.DataFrame({"nfl_id": [1, 2], "draft_year": [2023, 2025],
                                     "nfl_position": ["G", "T"]}),
            "games": pd.DataFrame({"game_id": [11, 12], "season": [2023, 2025],
                                   "season_type": ["REG", "REG"]}),
            "plays": pd.DataFrame({"game_id": [11, 11, 12], "play_id": [1, 2, 3],
                                   "nfl_id": [1, 1, 2], "pressure_allowed": [True, False, True],
                                   "sack_allowed": [0., 0., 0.]}),
            "combine": pd.DataFrame({"nfl_id": [1, 2], "combine_height": [75, 77],
                                     "combine_weight": [320, 310], "arm_length": [34, 35],
                                     "ten_yd_split": [1.7, 1.8], "forty": [5.2, 5.1],
                                     "short_shuttle": [4.6, 4.5]}),
            "tracking": pd.DataFrame({"event_id": [101]*20+[102]*20,
                                      "nfl_id": [1]*20+[2]*20,
                                      "entity_type": ["PLAYER"]*40,
                                      "time": pd.date_range("2025-01-01", periods=20, freq="100ms").astype(str).tolist()*2,
                                      "drill_name": ["PASS_PRO_MIRROR_DRILL"]*20+["PASS_PRO-MIRROR_DRILL"]*20,
                                      "s": [2.0]*20+[3.0]*20}),
        }

    def test_cohort_and_label_are_player_level(self):
        quality_gate(self.frames)
        table, split, cleaning = build_features(self.frames)
        self.assertEqual(split.set_index("nfl_id").loc[1, "split"], "development")
        self.assertEqual(split.set_index("nfl_id").loc[2, "split"], "holdout")
        self.assertEqual(table.set_index("nfl_id").loc[1, "pressure_rate"], .5)
        self.assertEqual(table.set_index("nfl_id").loc[2, "pressure_rate"], 1.)
        self.assertEqual(table.set_index("nfl_id").loc[1, "mirror_p90_speed"], 2.)
        self.assertEqual(int(cleaning.parse_failures.sum()), 0)

    def test_duplicate_play_fails_quality_gate(self):
        self.frames["plays"] = pd.concat([self.frames["plays"], self.frames["plays"].iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            quality_gate(self.frames)

    def test_nested_kaggle_extraction_is_found(self):
        with TemporaryDirectory() as directory:
            nested = Path(directory) / "nfl-big-data-bowl-2027"
            nested.mkdir()
            for name in REQUIRED:
                (nested / name).touch()
            self.assertEqual(resolve_data_dir(Path(directory)), nested)


if __name__ == "__main__":
    unittest.main()
