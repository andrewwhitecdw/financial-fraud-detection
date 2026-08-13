import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import scipy.stats as ss

# This test does not require a real cuDF installation.
cudf_mock = MagicMock()
cudf_mock.crosstab = MagicMock(
    side_effect=RuntimeError("cudf.crosstab should not be called on pandas data")
)
sys.modules["cudf"] = cudf_mock

import src.preprocess_TabFormer_lp as pp


def test_cramers_v_uses_pandas_crosstab():
    x = pd.Series(["a", "a", "b", "b", "c", "c"])
    y = pd.Series([0, 1, 0, 1, 0, 1])
    result = pp.cramers_v(x, y)

    cm = pd.crosstab(x, y).to_numpy()
    chi2 = ss.chi2_contingency(cm)[0]
    n = cm.sum().sum()
    r, k = cm.shape
    expected = np.sqrt(chi2 / (n * (min(k - 1, r - 1))))

