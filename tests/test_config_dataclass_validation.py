"""The distance configuration classes validate as seqdist does (reviewer item G2-10).

``seqdist(method="DUR")`` accepts its metric case-insensitively, but ``DURConfig`` refused
``"COS"``. The classes are mutable dataclasses whose validation ran at construction only,
so ``config.smoothing = -5`` afterwards went unchecked; ``as_dict()``, which hands the
options to ``seqdist``, now validates again, so a mutated value is refused with the
constructor's message. (The array fields that need the data's shape, such as
``OMConfig.indel_by_pos`` and ``TRATEConfig.weights``, are validated by ``seqdist``.)
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex import DHDConfig, DURConfig, OMConfig, TRATEConfig, seqdef, seqdist


@pytest.mark.parametrize("spelling", ["COS", "Cos", "cos"])
def test_dur_metric_is_case_insensitive_like_seqdist(spelling):
    config = DURConfig(metric=spelling)
    x = seqdef([list("AABBC"), list("ABBCC"), list("CCBBA")])
    np.testing.assert_array_equal(
        seqdist(x, method="DUR", **config.as_dict()), seqdist(x, method="DUR", metric=spelling)
    )


@pytest.mark.parametrize(
    "config,field,value,message",
    [
        (TRATEConfig(), "smoothing", -5.0, "smoothing must be non-negative"),
        (TRATEConfig(), "mode", "sideways", "mode must be one of"),
        (DHDConfig(), "smooth_window", 0, "smooth_window must be positive"),
        (DURConfig(), "metric", "euclid", "metric must be one of"),
    ],
)
def test_a_mutated_field_is_validated_when_the_config_is_used(config, field, value, message):
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.as_dict()


def test_control_unmodified_configs_still_convert():
    assert OMConfig().as_dict()["subm"] == 2.0
    assert DURConfig(metric="chi2").as_dict() == {"metric": "chi2"}
