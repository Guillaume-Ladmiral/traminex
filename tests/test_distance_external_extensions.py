"""Equal-width external reference vectors for the three Python distance extensions."""

import numpy as np
import pytest

import traminex as tx
from traminex.distances import python_kernels


@pytest.mark.parametrize(
    "method,options",
    [
        ("WHAM", {"weights": [1, 3, 2]}),
        ("DUR", {"metric": "l1"}),
        ("DUR", {"metric": "cos"}),
        ("DUR", {"metric": "chi2"}),
        ("JSD_TRANS", {}),
        ("JSD_TRANS", {"eps": 0.125}),
    ],
)
def test_external_extension_matches_square_internal_and_rectangular(method, options, monkeypatch):
    # Include a state observed only in the reference, and a shared alphabet.
    rows = [list(s) for s in ("ABA", "ABB", "BAA", "ABC")]
    x = tx.seqdef(rows[:-1], alphabet=list("ABC"), weights=[3, 1, 0])
    extended = tx.seqdef(rows, alphabet=list("ABC"))
    square = tx.seqdist(extended, method, **options)
    for idx in (1, 3):
        reference = tx.seqdef([rows[idx]], alphabet=list("ABC"))
        np.testing.assert_allclose(
            tx.seqdist(extended, method, refseq=idx + 1, **options), square[:, idx]
        )
        rectangle = tx.seqdist(extended, method, ref_sets=([2, 0, 1], [idx]), **options)
        np.testing.assert_allclose(rectangle[:, 0], square[[2, 0, 1], idx])
        with monkeypatch.context() as patch:

            def forbid(*args, **kwargs):
                pytest.fail("external reference entered a square distance engine")

            for name in ("pairwise", "_pairwise_rows", "_pairwise_apply"):
                patch.setattr(python_kernels, name, forbid)
            result = tx.seqdist(x, method, refseq=reference, **options)
        assert result.shape == (3,)
        np.testing.assert_allclose(result, square[:-1, idx], atol=1e-14)


@pytest.mark.parametrize("method", ["WHAM", "DUR", "JSD_TRANS"])
def test_external_extension_handles_missing_and_rejects_invalid_references(method):
    rows = [list("ABA"), ["B", None, "A"]]
    x = tx.seqdef(rows, alphabet=list("AB"))
    r = tx.seqdef([rows[1]], alphabet=list("AB"))
    with pytest.raises(ValueError, match="with_missing must be true"):
        tx.seqdist(x, method, refseq=r)
    np.testing.assert_allclose(
        tx.seqdist(x, method, refseq=r, with_missing=True),
        tx.seqdist(x, method, with_missing=True)[:, 1],
    )
    with pytest.raises(ValueError, match="exactly one sequence"):
        tx.seqdist(x, method, refseq=x, with_missing=True)
    with pytest.raises(ValueError, match="same alphabet"):
        tx.seqdist(x, method, refseq=tx.seqdef([list("ABC")]), with_missing=True)


@pytest.mark.parametrize(
    "method,options,reason",
    [
        ("WHAM", {"weights": [1]}, "sequence length"),
        ("DUR", {"metric": "invalid"}, "Unsupported DUR metric"),
        ("JSD_TRANS", {"eps": -1}, "eps must be finite"),
    ],
)
def test_external_extension_preserves_option_diagnostics(method, options, reason):
    x = tx.seqdef([list("ABA")], alphabet=list("AB"))
    with pytest.raises(ValueError, match=reason):
        tx.seqdist(x, method, refseq=x, **options)
