"""Numba's compiled kernels are cached between sessions, without changing a result.

``traminex/distances/python_kernels.py`` decorates its 19 Numba kernels with ``_cached_njit``, which is
``numba.njit(cache=True, ...)``, so that a new Python session reads the machine code an earlier session wrote instead
of compiling it again (2026-12-07 brief, part C). The three kernels of ``_rectangular.py`` stay uncached: they call
kernels of another file, and Numba's cache does not notice a change to another file.

Each case runs in a fresh subprocess, as a new session would, on a copy of the package (so the test writes no cache
into the checkout) and with the editable finder removed, so that the copy is what runs; ``TRAMINEX_BINDING=python``
selects the Numba route. Measured cases:

- with ``NUMBA_CACHE_DIR`` set, the 19 kernels cache and the three rectangular ones do not; a first session compiles
  and writes, a second reads the cache (hits, no misses), and both give the same bytes;
- with a read-only package folder and a read-only home and cache folder, nothing can be cached: the import still
  works, every kernel is uncached, and the results are the same bytes.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("numba", reason="the Numba backend is not installed")

CACHED = 19
UNCACHED = {"_lcs_between", "_om_matrix_between", "_om_scalar_between"}

_CHILD = r"""
import hashlib, json, sys
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in repr(f).lower()]
sys.path.insert(0, sys.argv[1])
import numpy as np
import traminex
from traminex.distances import pairwise, python_kernels as pk, _rectangular as rk
assert traminex.__file__.startswith(sys.argv[1]), traminex.__file__
codes = np.random.default_rng(20261207).integers(0, 5, size=(40, 25)).astype(np.int64)
subm = np.ones((5, 5)) - np.eye(5)
digest = {}
for name, kwargs in {"OM": {"method": "OM", "subm": subm, "indel": 1.0}, "LCS": {"method": "LCS"}}.items():
    d = np.ascontiguousarray(pairwise(codes, **kwargs), dtype=np.float64)
    digest[name] = hashlib.sha256(d.tobytes()).hexdigest()
def dispatchers(module):
    return {n: getattr(module, n) for n in dir(module) if hasattr(getattr(module, n), "_cache")}
kernels, rect = dispatchers(pk), dispatchers(rk)
used = [f for f in kernels.values() if f.signatures]
print(json.dumps({
    "digest": digest,
    "kernel_caches": sorted(type(f._cache).__name__ for f in kernels.values()),
    "rectangular_caches": {n: type(f._cache).__name__ for n, f in rect.items()},
    "used": len(used),
    "hits": sum(sum(f.stats.cache_hits.values()) for f in used),
    "misses": sum(sum(f.stats.cache_misses.values()) for f in used),
}))
"""


def _package_copy(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    shutil.copytree(
        ROOT / "traminex", root / "traminex", ignore=shutil.ignore_patterns("__pycache__", "*.so")
    )
    return root


def _run(root: Path, home: Path, cache_dir: Path | None) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME"}
    }
    env.update(
        HOME=str(home),
        XDG_CACHE_HOME=str(home / ".cache"),
        TRAMINEX_BINDING="python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("TRAMINEX_NUMBA", None)
    if cache_dir is not None:
        env["NUMBA_CACHE_DIR"] = str(cache_dir)
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _make_read_only(path: Path) -> None:
    for item in [path, *path.rglob("*")]:
        item.chmod(item.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _make_writable(path: Path) -> None:
    for item in [path, *path.rglob("*")]:
        item.chmod(item.stat().st_mode | stat.S_IWUSR)


def test_cached_kernels_are_read_back_with_identical_results(tmp_path: Path) -> None:
    root = _package_copy(tmp_path, "tree")
    home = tmp_path / "home"
    home.mkdir()
    cache = tmp_path / "numba-cache"
    first = _run(root, home, cache)
    second = _run(root, home, cache)

    assert first["kernel_caches"] == ["FunctionCache"] * CACHED
    assert first["rectangular_caches"] == dict.fromkeys(UNCACHED, "NullCache")
    assert first["used"] > 0 and first["misses"] == first["used"] and first["hits"] == 0
    assert any(cache.rglob("*.nbi")) and any(cache.rglob("*.nbc"))
    assert not (root / "traminex" / "distances" / "__pycache__").exists()

    assert second["used"] > 0 and second["hits"] == second["used"] and second["misses"] == 0
    assert second["digest"] == first["digest"]


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can write to read-only folders"
)
def test_read_only_package_without_a_cache_folder_still_imports(tmp_path: Path) -> None:
    root = _package_copy(tmp_path, "tree")
    home = tmp_path / "home"
    home.mkdir()
    reference = _run(_package_copy(tmp_path, "reference"), home, tmp_path / "numba-cache")
    _make_read_only(root)
    _make_read_only(home)
    try:
        result = _run(root, home, None)
    finally:
        _make_writable(root)
        _make_writable(home)

    assert result["kernel_caches"] == ["NullCache"] * CACHED
    assert result["used"] > 0 and result["hits"] == 0
    assert result["digest"] == reference["digest"]
    assert not (root / "traminex" / "distances" / "__pycache__").exists()
    assert not any(home.rglob("*.nb*"))
