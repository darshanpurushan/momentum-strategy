import pandas as pd
import pytest

from momentum_quality import classify_momentum_quality, rolling_momentum_quality


@pytest.mark.parametrize("calculate", [classify_momentum_quality, rolling_momentum_quality])
@pytest.mark.parametrize("length", [1, 5])
def test_duplicate_selected_ticker_is_ambiguous(calculate, length):
    prices = pd.DataFrame([[101., 105.]] * length, columns=["ABC", "ABC"])
    with pytest.raises(ValueError, match="Multiple price columns.*ABC"):
        calculate(prices, "ABC", windows={"short": 2})
