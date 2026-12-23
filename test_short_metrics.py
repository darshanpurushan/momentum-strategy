import json
import unittest

import pandas as pd

from backtest import run_backtest


class ShortWindowMetricsTests(unittest.TestCase):
    def test_undefined_volatility_can_be_exported_as_json(self):
        for count in (1, 2):
            with self.subTest(count=count):
                prices = pd.DataFrame({"A": [100., 101.][:count]})
                metrics = run_backtest(prices, start_index=0)["metrics"]
                exported = json.loads(json.dumps(metrics, allow_nan=False))
                for portfolio in ("strategy", "benchmark"):
                    self.assertIsNone(exported[portfolio]["annual_vol"])

    def test_measured_zero_volatility_is_preserved(self):
        prices = pd.DataFrame({"A": [100., 100., 100.]})
        metrics = run_backtest(prices, start_index=0)["metrics"]
        self.assertEqual(metrics["benchmark"]["annual_vol"], 0.)
