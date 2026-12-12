"""Limites do piloto: validacao isolada, amostra finita e EMA estrita."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.pilot_importance import (
    TimedBatches, apply_ema, pilot_indices, require_idle_gpu,
    require_same_ids, validation_years,
)


class PilotTests(unittest.TestCase):
    def test_evenly_spread_selection_is_bounded(self):
        indices = pilot_indices(1680, 16)
        self.assertEqual(len(indices), 16)
        self.assertEqual(len(set(indices)), 16)
        self.assertEqual((indices[0], indices[-1]), (0, 1679))
        self.assertEqual(pilot_indices(3, 16), [0, 1, 2])
        for count in (0, 1, 17, 1680):
            with self.assertRaises(ValueError):
                pilot_indices(1680, count)

    def test_calibration_and_blind_years_are_rejected(self):
        split = SimpleNamespace(folds=[(1960, 2014, 2015, 2019)],
                                calibration_years=(2020, 2021),
                                blind_test_years=(2022, 2025))
        cfg = SimpleNamespace(split=split)
        train, validation = validation_years(cfg, 0)
        self.assertEqual(len(train), 55)
        self.assertEqual(validation, list(range(2015, 2020)))
        for bounds in [(1960, 2014, 2015, 2020), (1960, 2014, 2022, 2025),
                       (1960, 2014, 2010, 2019)]:
            split.folds = [bounds]
            with self.assertRaises(ValueError):
                validation_years(cfg, 0)

    def test_ema_is_complete_and_copied(self):
        model = torch.nn.Linear(2, 1)
        state = {key: torch.full_like(value, 3) for key, value in model.state_dict().items()}
        apply_ema(model, state)
        self.assertTrue(all(torch.equal(value, state[key])
                            for key, value in model.state_dict().items()))
        with self.assertRaises(RuntimeError):
            apply_ema(model, {})
        with self.assertRaises(RuntimeError):
            apply_ema(model, {"weight": state["weight"]})
        with self.assertRaises(RuntimeError):
            apply_ema(model, {**state, "weight": torch.zeros(1, 3)})

    def test_data_identity_mismatch_is_rejected(self):
        require_same_ids({"STATS_ID": "a"}, {"STATS_ID": "a"})
        with self.assertRaises(RuntimeError):
            require_same_ids({"STATS_ID": "a"}, {"STATS_ID": "b"})

    def test_busy_gpu_is_rejected(self):
        with patch("scripts.pilot_importance.subprocess.run",
                   return_value=SimpleNamespace(stdout="")):
            require_idle_gpu()
        with patch("scripts.pilot_importance.subprocess.run",
                   return_value=SimpleNamespace(stdout="987654321\n")):
            with self.assertRaises(RuntimeError):
                require_idle_gpu()

    def test_timing_does_not_fetch_extra_dates(self):
        loader = [{"issue_date": [f"2015-03-{day:02d}"]} for day in range(16, 20)]
        wrapped = TimedBatches(loader, lambda: None)
        for batch in wrapped:
            self.assertEqual(len(batch["issue_date"]), 1)
        self.assertEqual(len(wrapped.records), 4)
        self.assertTrue(wrapped.records[0]["warmup"])
        self.assertFalse(wrapped.records[-1]["warmup"])


if __name__ == "__main__":
    unittest.main()
