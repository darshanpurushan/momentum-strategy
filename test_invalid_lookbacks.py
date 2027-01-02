import pandas as pd
import pytest

from momentum_quality import classify_momentum_quality, rolling_momentum_quality


@pytest.mark.parametrize("calculate", [classify_momentum_quality, rolling_momentum_quality])
@pytest.mark.parametrize("window", [0, -1, True, 1.5, "2"])
def test_invalid_lookbacks_fail_before_return_calculation(calculate, window):
    prices = pd.DataFrame({"A": [100., 103., 105., 108.]})
    with pytest.raises(ValueError, match="custom.*positive integer"):
        calculate(prices, "A", windows={"custom": window})
