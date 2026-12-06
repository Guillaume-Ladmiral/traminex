"""R's weighted dissrf statistics with the weighted total of TX-INT-20261122-023.

R's dissrf divides a weighted residual by the unweighted ``sum(gmedoid.dist^pow)``
(dissrf.R:59, 167); traminex weights that total too. The residual is the same in both, so
traminex's R2 follows from R's: ``1 - (1 - R2_R) * S_u / S_w``, with ``S_u`` and ``S_w`` the
unweighted and weighted sums of the distances to the weighted global medoid, computed here
from the matrix. F and its p-value follow from R2 with R's formulas (dissrf.R:254-259).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats


def corrected_statistics(
    r_statistics,
    diss: np.ndarray,
    weights,
    *,
    k: int,
    squared: bool = False,
    pow: Optional[float] = None,
) -> np.ndarray:
    """[R2, F, p] that traminex gives where R reports ``r_statistics`` for weighted data."""
    D = np.asarray(diss, dtype=float)
    n = D.shape[0]
    w = n * np.asarray(weights, dtype=float) / float(np.sum(weights))
    exponent = float(pow) if pow is not None else (2.0 if squared else 1.0)
    medoid = int(np.argmin((D ** (2.0 if squared else 1.0) * w[None, :]).sum(axis=1)))
    distances = D[:, medoid] ** exponent
    r2 = 1.0 - (1.0 - float(np.ravel(r_statistics)[0])) * distances.sum() / float(
        np.sum(w * distances)
    )
    wsum = float(np.sum(w))
    f_statistic = (r2 / (k - 1)) / ((1.0 - r2) / (wsum - k))
    p_value = 1.0 - stats.f.cdf(f_statistic, k - 1, wsum - k)
    return np.array([r2, f_statistic, p_value])
