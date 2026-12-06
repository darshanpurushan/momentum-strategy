import unittest
import numpy as np
import pandas as pd
from momentum_strategy import momentum_signals


class SignalPriceDomainTests(unittest.TestCase):
    def test_invalid_prices_rejected_on_short_and_bearish_histories(self):
        for length in (3, 70):
            for value in (0., -1., np.inf, -np.inf):
                with self.subTest(length=length, value=value):
                    prices = pd.DataFrame({'A': np.linspace(200., 100., length)})
                    prices.iloc[-1, 0] = value
                    with self.assertRaisesRegex(ValueError, 'finite positive'):
                        momentum_signals(prices, length - 1)

    def test_valid_bearish_history_and_future_invalid_quote(self):
        prices = pd.DataFrame({'A': list(np.linspace(200., 100., 70)) + [-1.]})
        signals = momentum_signals(prices, 69)
        self.assertEqual([(s['ticker'], s['signal']) for s in signals], [('A', 'SELL')])

    def test_missing_current_quote_still_suppresses_signal(self):
        prices = pd.DataFrame({'A': np.linspace(200., 100., 70)})
        prices.iloc[-1, 0] = np.nan
        self.assertEqual(momentum_signals(prices, 69), [])
