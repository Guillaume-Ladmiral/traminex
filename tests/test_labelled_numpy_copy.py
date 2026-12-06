"""Public array conversion of labelled rates, costs and duration variances."""

import numpy as np
import pytest

import traminex as tx


@pytest.mark.parametrize("kind", ["trate", "cost", "variance"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("copy", [False, True, None])
@pytest.mark.parametrize("bare", [True, False])
def test_labelled_numpy_copy_contract(kind, dtype, copy, bare):
    x = tx.seqdef([list("AAB"), list("ABB"), list("BAA")])
    if kind == "trate":
        obj = tx.seqtrate(x, time_varying=True)
    elif kind == "cost":
        obj = tx.seqcost(x, "TRATE", time_varying=True)["sm"]
    else:
        obj = tx.seqivardur(x)
    base = np.asarray(obj)
    value = base if bare else obj
    numpy2 = np.lib.NumpyVersion(np.__version__) >= "2.0.0"
    if copy is False and dtype != base.dtype and numpy2:
        with pytest.raises(ValueError):
            np.array(value, dtype=dtype, copy=False)
    else:
        result = (
            np.asarray(value, dtype=dtype)
            if copy is None
            else np.array(value, dtype=dtype, copy=copy)
        )
        assert result.dtype == dtype
        assert np.shares_memory(result, base) == (dtype == base.dtype and copy is not True)
        np.testing.assert_allclose(result, base, rtol=1e-6)
