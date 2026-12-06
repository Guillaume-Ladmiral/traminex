"""Cross-domain association for categorical state sequences."""

from __future__ import annotations

import warnings
from collections import Counter
from itertools import combinations
from math import erfc, prod, sqrt
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .sequences import STSList
from .sequences import alphabet as sequence_alphabet


def _binary_counts(values: np.ndarray) -> tuple[list[int], int]:
    """Express represented values as integers in a common binary unit."""
    if values.dtype.kind in "iu":
        return [int(value) for value in values.flat], 0
    ratios = [value.as_integer_ratio() for value in values.flat]
    bits = max((denominator.bit_length() - 1 for _, denominator in ratios), default=0)
    return [
        numerator << (bits + 1 - denominator.bit_length()) for numerator, denominator in ratios
    ], -bits


def _extended_deviance(observed: np.ndarray, expected: np.ndarray, difference: np.ndarray) -> float:
    """Poisson deviance contributions keep small cells beside nearly equal huge margins."""
    terms = expected.copy()  # An empty observed cell contributes its expected mass.
    positive = (observed > 0) & (expected > 0)
    close = positive & (np.abs(difference) < 1e-5 * expected)
    relative = difference[close] / expected[close]
    # (1+r)*log(1+r)-r, avoiding cancellation near r = 0.
    terms[close] = expected[close] * relative**2 * (0.5 - relative / 6 + relative**2 / 12)
    far = positive & ~close
    terms[far] = observed[far] * np.log(observed[far] / expected[far]) - difference[far]
    return float(2 * terms.sum())


def _dense_fit(counts: np.ndarray, exponent: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit independence and calculate residuals before rounding to floating point."""
    row = counts.sum(axis=1)
    column = counts.sum(axis=0)
    total = sum(row)
    numerator = row[:, None] * column
    delta = counts * total - numerator
    factor = np.ldexp(np.longdouble(1) / np.longdouble(total), exponent)
    return numerator.astype(np.longdouble) * factor, delta.astype(np.longdouble) * factor


def _support_cycles(support: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find the fundamental cycles of the bipartite graph of allowed cells."""
    rows, columns = support.shape
    edges: list[list[tuple[int, int]]] = [[] for _ in range(rows + columns)]
    coordinates = np.argwhere(support)
    for edge, (i, j) in enumerate(coordinates):
        edges[i].append((rows + j, edge))
        edges[rows + j].append((i, edge))

    parents: dict[int, tuple[int, int]] = {}
    tree_edges = set()
    for root, neighbors in enumerate(edges):
        if not neighbors or root in parents:
            continue
        parents[root] = (root, -1)
        pending = [root]
        while pending:
            node = pending.pop()
            for neighbor, edge in edges[node]:
                if neighbor not in parents:
                    parents[neighbor] = (node, edge)
                    tree_edges.add(edge)
                    pending.append(neighbor)

    cycles = []
    for edge, (row, col) in enumerate(coordinates):
        if edge in tree_edges:
            continue
        node = int(row)
        left: dict[int, int] = {}
        path: list[int] = []
        while node not in left:
            left[node] = len(path)
            node, step = parents[node]
            path.append(step)
        node = rows + int(col)
        right = []
        while node not in left:
            node, step = parents[node]
            right.append(step)
        path = path[: left[node]] + right[::-1]
        cycles.append((np.array([edge, *path[1::2]]), np.array(path[::2])))
    return cycles


def _cycle_gap(positive: np.ndarray, negative: np.ndarray) -> np.longdouble:
    """Log of the alternating product ratio, retaining near-unit ratios."""
    p, pn = np.frexp(positive)
    n, nn = np.frexp(negative)
    power = int(pn.sum() - nn.sum())
    if abs(power) < 8:
        numerator = np.ldexp(p.prod(), power)
        denominator = n.prod()
        if denominator / 2 < numerator < 2 * denominator:
            return np.log1p((numerator - denominator) / denominator)
    return (np.log(p).sum() - np.log(n).sum()) + power * np.log(np.longdouble(2))


def _balance_cycle(positive: np.ndarray, negative: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimize Poisson deviance along one margin-preserving direction."""
    gap = _cycle_gap(positive, negative)
    step = -gap / (np.reciprocal(positive).sum() + np.reciprocal(negative).sum())
    pmin, nmin = positive.min(), negative.min()
    if -pmin / 4 < step < nmin / 4:
        # At an interior root the log1p increments keep a tiny transfer
        # visible even when the two products agree to many digits.
        transfer = step
        for _ in range(8):
            error = gap + np.log1p(transfer / positive).sum() - np.log1p(-transfer / negative).sum()
            derivative = np.reciprocal(positive + transfer).sum()
            derivative += np.reciprocal(negative - transfer).sum()
            updated = transfer - error / derivative
            if not -pmin < updated < nmin:
                break
            if updated == transfer:
                return positive + transfer, negative - transfer
            transfer = updated
        else:
            return positive + transfer, negative - transfer

    # Parameterize the two minima on a logit scale. This keeps both positive
    # even when the solution lies too close to the boundary to subtract a step.
    mass = pmin + nmin
    pbase, nbase = positive - pmin, negative - nmin
    low, high = -np.longdouble(4096), np.longdouble(4096)
    for _ in range(85):
        point = (low + high) / 2
        ratio = np.exp(-abs(point))
        large = mass / (1 + ratio)
        first, second = (large * ratio, large) if point < 0 else (large, large * ratio)
        pfit, nfit = pbase + first, nbase + second
        gap = _cycle_gap(pfit, nfit)
        if gap == 0 or point == low or point == high:
            break
        if gap < 0:
            low = point
        else:
            high = point
    return pfit, nfit


def _cycle_newton_direction(
    fitted: np.ndarray, basis: np.ndarray, errors: np.ndarray
) -> np.ndarray | None:
    weighted = basis / np.sqrt(fitted)[:, None]
    scales = np.sqrt((weighted**2).sum(axis=0))
    weighted /= scales
    rhs = errors / scales
    magnitude = np.max(np.abs(rhs))
    if magnitude == 0:
        return np.zeros_like(fitted)
    try:
        direction = np.linalg.solve(
            (weighted.T @ weighted).astype(float), (rhs / magnitude).astype(float)
        )
    except np.linalg.LinAlgError:
        return None
    change = -((basis @ (direction / scales)) * magnitude)
    return change if np.all(np.isfinite(change)) else None


def _joint_cycle_step(
    fitted: np.ndarray, cycles: list[tuple[np.ndarray, np.ndarray]], basis: np.ndarray
) -> np.ndarray:
    """Take a preconditioned Newton step that stays on positive support."""
    errors = np.array([_cycle_gap(fitted[p], fitted[n]) for p, n in cycles])
    change = _cycle_newton_direction(fitted, basis, errors)
    if change is None:
        return fitted
    decreasing = change < 0
    limit = np.min(fitted[decreasing] / -change[decreasing], initial=np.inf)
    step = min(1, limit * np.longdouble("0.9"))
    for _ in range(16):
        candidate = fitted + step * change
        next_errors = [_cycle_gap(candidate[p], candidate[n]) for p, n in cycles]
        if np.max(np.abs(next_errors)) < np.max(np.abs(errors)):
            return candidate
        step /= 2
    return fitted


def _near_null_adjustment(
    observed: np.ndarray, products: list[tuple[int, int]], basis: np.ndarray
) -> np.ndarray | None:
    """Measure small transfers relative to the represented observed counts."""
    if any(1000 * abs(a - b) > b for a, b in products):
        return None
    initial = []
    for a, b in products:
        delta = abs(a - b)
        # Limit the exponent of the intermediate integers separately. The
        # ratio may be much smaller than the precision of either product.
        shift_delta = max(0, delta.bit_length() - 80)
        shift_b = max(0, b.bit_length() - 80)
        ratio = np.ldexp(
            np.longdouble(delta >> shift_delta) / np.longdouble(b >> shift_b),
            shift_delta - shift_b,
        )
        initial.append(np.log1p(ratio if a >= b else -ratio))
    initial_error = np.asarray(initial)
    limit = np.max(np.abs(initial_error)) * 1e-15
    adjustment = np.zeros_like(observed)
    for _ in range(8):
        relative = adjustment / observed
        if np.max(np.abs(relative)) >= 0.01:
            return None
        error = initial_error + basis.T @ np.log1p(relative)
        if np.max(np.abs(error)) <= limit:
            return adjustment
        step = _cycle_newton_direction(observed + adjustment, basis, error)
        if step is None:
            return None
        adjustment += step
    return None


def _structural_fit(
    counts: np.ndarray, observed: np.ndarray, exponent: int
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Fit positive counts on their observed support by balancing cycle odds.

    A free cycle preserves both margins. All alternating products must
    balance at the unique Poisson fit, and bridges are fixed by the margins.
    The cycle rank is the number of cells less the rank of the row/column
    design, including disconnected components and omitting empty margins.
    """
    support = counts > 0
    cycles = _support_cycles(support)
    integers = counts[support]
    products = [(prod(integers[p]), prod(integers[n])) for p, n in cycles]
    degrees = len(cycles)
    if all(a == b for a, b in products):
        return observed, np.zeros_like(observed), degrees
    if degrees == 1 and cycles[0][0].size == 2:
        # On a single four-cell cycle the quadratic terms in the product
        # equation cancel. Evaluate both fitted cells and residuals exactly.
        positive, negative = cycles[0]
        a, b = products[0]
        transfer = b - a
        denominator = sum(integers[positive]) + sum(integers[negative])
        factor = np.ldexp(np.longdouble(1) / np.longdouble(denominator), exponent)
        fitted_counts = integers * denominator
        fitted_counts[positive] += transfer
        fitted_counts[negative] -= transfer
        signs = np.zeros(integers.size, dtype=np.longdouble)
        signs[positive], signs[negative] = -1, 1
        expected = observed.copy()
        expected[support] = fitted_counts.astype(np.longdouble) * factor
        difference = np.zeros_like(observed)
        difference[support] = signs * (np.longdouble(transfer) * factor)
        return expected, difference, degrees

    fitted = observed[support].copy()
    # Joint steps help when the fundamental cycles share cells. Bound the
    # dense Hessian so large sparse tables can use the coordinate solver.
    basis = None
    if degrees <= 64 and degrees * fitted.size <= 100_000:
        basis = np.zeros((fitted.size, degrees), dtype=np.longdouble)
        for i, (positive, negative) in enumerate(cycles):
            basis[positive, i] = 1
            basis[negative, i] = -1
        adjustment = _near_null_adjustment(fitted, products, basis)
        if adjustment is not None:
            expected = observed.copy()
            expected[support] = fitted + adjustment
            difference = np.zeros_like(observed)
            difference[support] = -adjustment
            return expected, difference, degrees
    for _ in range(256):
        previous = fitted.copy()
        for positive, negative in cycles:
            pfit, nfit = _balance_cycle(fitted[positive], fitted[negative])
            fitted[positive], fitted[negative] = pfit, nfit
        if basis is not None:
            fitted = _joint_cycle_step(fitted, cycles, basis)
        if np.all(np.abs(fitted - previous) <= 2e-16 * fitted) and all(
            abs(_cycle_gap(fitted[p], fitted[n])) < 2e-15 for p, n in cycles
        ):
            expected = observed.copy()
            expected[support] = fitted
            if all(
                np.allclose(expected.sum(axis=axis), observed.sum(axis=axis), rtol=2e-15, atol=0)
                for axis in (0, 1)
            ):
                return expected, observed - expected, degrees
            break
    return None, None, degrees


def _independence_lrt_pearson(
    xtab: np.ndarray,
    struct_zero: bool,
    *,
    exponent: int | None = None,
) -> tuple[float, float, int]:
    """Return the likelihood ratio, Pearson statistic and degrees of freedom."""
    if exponent is None:
        values, exponent = _binary_counts(xtab)
        counts = np.asarray(values, dtype=object).reshape(xtab.shape)
    else:
        counts = xtab.astype(object, copy=False)
    rows, columns = xtab.shape
    degrees = max((rows - 1) * (columns - 1), 0) if rows and columns else 0
    observed = np.ldexp(counts.astype(np.longdouble), exponent)
    if not np.any(counts):
        return float("nan"), float("nan"), 0 if struct_zero else degrees

    if struct_zero and np.any(counts == 0):
        expected, difference, degrees = _structural_fit(counts, observed, exponent)
        if expected is None or difference is None:
            warnings.warn("algorithm did not converge", UserWarning, stacklevel=3)
            return float("nan"), float("nan"), degrees
    else:
        expected, difference = _dense_fit(counts, exponent)

    pearson = np.sum(
        np.divide(difference**2, expected, out=np.zeros_like(expected), where=expected > 0)
    )
    likelihood = _extended_deviance(observed, expected, difference)
    # Keep extended range when conversion would destroy a normalized effect size.
    limits = np.finfo(float)
    if pearson == 0 or limits.tiny <= pearson <= limits.max:
        pearson = float(pearson)
    return likelihood, pearson, degrees


def _association_tail(statistic: float, degrees: int) -> float:
    if degrees == 1:
        return erfc(sqrt(statistic / 2))
    return float(chi2.sf(statistic, degrees))


def _decoded_panel(sequence: STSList, with_missing: bool) -> tuple[np.ndarray, list[str]]:
    """Decode an STSList into state labels and its cross-table level order."""
    if not isinstance(sequence, STSList):
        raise TypeError("seqdata_dom must contain STSList objects")
    sequence = sequence._canonicalized()
    labels = np.asarray(sequence.alphabet, dtype=object)
    if np.any(sequence.data < 0) or np.any(sequence.data >= labels.size):
        raise ValueError("sequence data contain codes outside the declared alphabet")
    decoded = labels[sequence.data]
    levels = list(sequence_alphabet(sequence, with_missing=False))
    # R keeps the missing row and column of every domain with with.missing,
    # missing cells or not (seqdomassoc.R:206-208; TX-AUD-20261011-013).
    if with_missing and sequence.nr not in levels:
        levels.append(sequence.nr)
    return decoded, levels


def _representative_panels(
    domains: Sequence[STSList],
    rep_method: str,
    diss_dom: Sequence[np.ndarray] | None,
    weights: np.ndarray,
    *,
    weighted: bool,
    seqrep_args: Mapping[str, object] | None,
    seqrf_args: Mapping[str, object] | None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Resolve overall, representative, or equal-frequency panels."""
    if rep_method == "overall":
        return [np.asarray(domain.data) for domain in domains], weights
    if diss_dom is None:
        raise ValueError("Except for rep_method='overall', diss_dom must be supplied")
    if len(diss_dom) != len(domains):
        raise ValueError("diss_dom should be a list of same length as seqdata_dom")

    panels: list[np.ndarray] = []
    if rep_method == "rep":
        from .cluster import seqrep

        # As R (seqdomassoc.R:79-80), a given mapping replaces the defaults; seqrep's
        # own defaults then apply to what it leaves out (TX-AUD-20261011-012).
        options: dict[str, object] = (
            {"coverage": 0.8, "pradius": 0.1} if seqrep_args is None else dict(seqrep_args)
        )
        for domain, distances in zip(domains, diss_dom):
            result = seqrep(
                domain,
                diss=np.asarray(distances, dtype=float),
                weighted=weighted,
                **options,  # type: ignore[arg-type]
            )
            distance_map = np.asarray(result["distance_matrix"], dtype=float)
            nearest = np.nanargmin(distance_map, axis=1)
            representatives = np.asarray(result["representatives"])
            panels.append(representatives[nearest])
        return panels, weights

    if rep_method == "eq.group":
        from .repseq_rf import seqrf

        options = {"k": 20} if seqrf_args is None else dict(seqrf_args)
        last_result: dict[str, Any] | None = None
        for domain, distances in zip(domains, diss_dom):
            last_result = seqrf(
                domain,
                np.asarray(distances, dtype=float),
                weighted=weighted,
                **options,  # type: ignore[arg-type]
            )
            panels.append(np.asarray(last_result["seqtoplot"]))
        assert last_result is not None
        heights = np.asarray(last_result["rf"]["heights"], dtype=float)
        return panels, heights * domains[0].nseq

    raise ValueError(f"Unknown rep_method: {rep_method}")


def _code_panels_as_labels(
    panels: Sequence[np.ndarray],
    domains: Sequence[STSList],
) -> list[np.ndarray]:
    decoded: list[np.ndarray] = []
    for panel, domain in zip(panels, domains):
        labels = np.asarray(domain.alphabet, dtype=object)
        codes = np.asarray(panel)
        if np.any(codes < 0) or np.any(codes >= labels.size):
            raise ValueError("representative sequence contains an unknown state code")
        decoded.append(labels[codes])
    return decoded


def _cross_table(
    left: np.ndarray,
    right: np.ndarray,
    left_levels: Sequence[str],
    right_levels: Sequence[str],
    weights: np.ndarray,
    wrange: tuple[int, int] | None,
) -> tuple[np.ndarray, int]:
    """Accumulate position-wise or within-person window counts exactly."""
    left_lookup = {state: index for index, state in enumerate(left_levels)}
    right_lookup = {state: index for index, state in enumerate(right_levels)}
    integers, exponent = _binary_counts(weights)
    low, high = wrange if wrange is not None else (0, 0)
    max_terms = left.size * max(1, min(right.shape[1], high - low + 1))
    largest = max(integers, default=0)
    dtype = np.int64 if largest * max_terms <= np.iinfo(np.int64).max else object
    table = np.zeros((len(left_levels), len(right_levels)), dtype=dtype)
    # R's window can cross people and ignores the weights (seqdomassoc.R:277-301).
    for case, weight in enumerate(integers):
        for position in range(left.shape[1]):
            left_index = left_lookup.get(left[case, position])
            if left_index is None:
                continue
            for other in range(max(0, position + low), min(right.shape[1], position + high + 1)):
                right_index = right_lookup.get(right[case, other])
                if right_index is not None:
                    table[left_index, right_index] += weight
    return table, exponent


def _association_pairs(names: Sequence[str]) -> list[tuple[int, int, str]]:
    """Reserve historical labels before assigning suffixes to collisions."""
    parts = [set(name.split(" x ")) for name in names]
    pairs = [
        (i, j, f"{names[i]}_with_{names[j]}")
        for i, j in combinations(range(len(names)), 2)
        if parts[i].isdisjoint(parts[j])
    ]
    reserved = {label for _, _, label in pairs}
    occurrences: Counter[str] = Counter()
    resolved = []
    for i, j, label in pairs:
        base = label
        while occurrences[base]:
            label = f"{base} [{occurrences[base]}]"
            if label not in reserved:
                reserved.add(label)
                break
            occurrences[base] += 1
        occurrences[base] += 1
        resolved.append((i, j, label))
    return resolved


def seqdomassoc(
    seqdata_dom: Sequence[STSList],
    *,
    assoc: str | Sequence[str] = ("LRT", "V"),
    rep_method: str = "overall",
    diss_dom: Sequence[np.ndarray] | None = None,
    wrange: Sequence[float] | None = None,
    cross_table: bool = False,
    seqrep_args: Mapping[str, object] | None = None,
    seqrf_args: Mapping[str, object] | None = None,
    with_missing: bool = False,
    weighted: bool = True,
    struct_zero: bool = True,
    p_value: bool = True,
    dnames: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute pairwise LRT and Cramer's V associations between domains.

    With ``wrange = (low, high)`` the cross-table counts, for each person, the
    state at position p in the first domain against the states at p + low ..
    p + high in the second, weighted by the person's weight, over the levels of
    the position-wise table. This corrects R, whose seqxtabs.win windows the
    column-major unlist of all cases and so mixes people (TX-AUD-20261011-009).

    ``weighted=False`` also selects the representatives (``rep``) and the
    groups (``eq.group``) without weights. R means to pass unit weights to
    seqrep, but seqrep drops them, and its seqrf keeps the object weights
    (seqdomassoc.R:86, 121-122), so R's representatives stay weighted; this
    is a recorded correction (TX-AUD-20261011-011).
    With ``struct_zero=True`` only positive cells are admissible. Residual
    degrees of freedom are calculated from the rank on that support. A
    saturated fit has zero deviance and effect size (where defined) and
    NaN inferential tails. An unreliable fit warns and reports NaN statistics.
    With ``struct_zero=False`` observed zeros are sampling zeros.

    Rows and cross-tables share pair identifiers. When joined domain names
    collide, later occurrences receive a numbered suffix that avoids existing
    identifiers. Pairs sharing a component delimited by ``" x "`` are excluded.
    """
    if not isinstance(seqdata_dom, (list, tuple)) or len(seqdata_dom) < 2:
        raise ValueError("seqdata_dom should be a list of at least two state sequence objects")
    domains = list(seqdata_dom)
    if any(not isinstance(domain, STSList) for domain in domains):
        raise TypeError("seqdata_dom must contain STSList objects")
    domains = [domain._canonicalized() for domain in domains]
    n_cases = domains[0].nseq
    if any(domain.nseq != n_cases for domain in domains):
        raise ValueError("all domains must have the same number of cases")
    if any(domain.seqlen != domains[0].seqlen for domain in domains):
        raise ValueError("all domains must have the same sequence width")

    # One measure may be given as a string, as R's character vector of length 1
    # (seqdomassoc.Rd; TX-AUD-20261010-062).
    requested = tuple(
        str(value).upper() for value in ([assoc] if isinstance(assoc, str) else assoc)
    )
    if not requested or any(value not in {"LRT", "V"} for value in requested):
        raise ValueError("bad assoc values; allowed values are LRT and V")
    if rep_method not in {"overall", "rep", "eq.group"}:
        raise ValueError(f"Unknown rep_method: {rep_method}")
    if rep_method != "overall":
        if diss_dom is None or not isinstance(diss_dom, (list, tuple)):
            raise ValueError("Except for rep_method='overall', diss_dom must be a list")
        if len(diss_dom) != len(domains):
            raise ValueError("diss_dom should be a list of same length as seqdata_dom")

    resolved_window: tuple[int, int] | None = None
    if wrange is not None and not np.all(np.asarray(wrange) == 0):
        window = np.asarray(wrange, dtype=int).reshape(-1)
        if window.size != 2 or window[0] > window[1]:
            raise ValueError("wrange[0] cannot be larger than wrange[1]")
        resolved_window = (int(window[0]), int(window[1]))

    names = list(dnames) if dnames is not None else [f"Dom{i}" for i in range(1, len(domains) + 1)]
    if len(names) != len(domains):
        raise ValueError("dnames must have one name per domain")
    raw_weights = domains[0].weights if weighted else None
    if raw_weights is None:
        case_weights = np.ones(n_cases, dtype=float)
    else:
        case_weights = np.asarray(raw_weights, dtype=float).copy()
        if case_weights.shape != (n_cases,):
            raise ValueError("sequence weights must have one value per case")

    levels: list[list[str]] = []
    for domain in domains:
        _, domain_levels = _decoded_panel(domain, with_missing)
        levels.append(domain_levels)
    code_panels, analysis_weights = _representative_panels(
        domains,
        rep_method,
        diss_dom,
        case_weights,
        weighted=weighted,
        seqrep_args=seqrep_args,
        seqrf_args=seqrf_args,
    )
    panels = _code_panels_as_labels(code_panels, domains)
    if any(panel.shape != panels[0].shape for panel in panels):
        raise ValueError(
            "all representative panels must have the same number of cases and positions"
        )
    if analysis_weights.shape != (panels[0].shape[0],):
        raise ValueError("analysis weights must have one value per representative case")

    rows: list[dict[str, float | int]] = []
    row_names: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    for left_index, right_index, pair_name in _association_pairs(names):
        counts, exponent = _cross_table(
            panels[left_index],
            panels[right_index],
            levels[left_index],
            levels[right_index],
            analysis_weights,
            resolved_window,
        )
        if cross_table:
            with np.errstate(over="ignore"):
                public_counts = np.ldexp(counts.astype(np.longdouble), exponent).astype(float)
            tables[pair_name] = pd.DataFrame(
                public_counts,
                index=pd.Index(levels[left_index], name=names[left_index]),
                columns=pd.Index(levels[right_index], name=names[right_index]),
            )

        likelihood, pearson, degrees = _independence_lrt_pearson(
            counts, struct_zero, exponent=exponent
        )
        result: dict[str, float | int] = {"df": int(degrees)}
        if "LRT" in requested:
            result["LRT"] = likelihood
            if p_value:
                result["p(LRT)"] = _association_tail(likelihood, degrees)
        if "V" in requested:
            total = np.ldexp(np.longdouble(sum(counts.astype(object).flat)), exponent)
            dimension = min(counts.shape) - 1
            result["v"] = (
                float(np.sqrt(pearson / (total * dimension)))
                if total > 0 and dimension > 0
                else float("nan")
            )
            if p_value:
                result["p(v)"] = _association_tail(float(pearson), degrees)
        rows.append(result)
        row_names.append(pair_name)

    output = pd.DataFrame(rows, index=row_names)
    if "df" in output:
        output["df"] = output["df"].astype(np.int64)
    if cross_table:
        output.attrs["cross_tables"] = tables
    return output
