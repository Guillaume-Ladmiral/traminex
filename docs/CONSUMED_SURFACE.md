# Surface consumed by the sibling projects

The public API is the 226 names of `traminex/api_manifest.py`. The sibling
projects of the family (`ECOSYSTEM.md`) also import traminex objects by
module path, some of them outside the manifest. This page lists every such
import in their package sources (tests, benchmarks and scripts are left out),
read on 2026-10-18 (audit TX-AUD-20261010-048). They are a contract in
practice: renaming, moving or changing one of them breaks the consumer, so a
change to any of them is decided with the siblings in view (the siblings are
on standby; no sibling is changed from this repository).
`tests/test_consumed_surface.py` requires every path below to resolve.
The row for `sequences._selected_sequence_ids` was added on 2026-11-24: weightedcluster's
`fuzzy.py` imports this private helper since its commit `6e517d6` of 2026-11-23, to name
repeated rows as R's `[.data.frame` does, because traminex has no public row selection.

flexscanx's package source imports nothing from traminex (it adapts code and
names traminex only in comments). A name imported from the root package that
is in the manifest is not listed: it is the public API.

| Module | Name | Consumer | In the manifest |
|---|---|---|---|
| `traminex.format` | `STS_to_SPELL` | py_seqplot: `py_seqplot/_series.py` | yes (imported by module path) |
| `traminex.sequences` | `STSList` | py_seqplot: `py_seqplot/_series.py` | yes (imported by module path) |
| `traminex.visualization.series` | `resolve_sort_order` | py_seqplot: `py_seqplot/_series.py` | no |
| `traminex.diss` | `dissassoc` | weightedcluster: `weightedcluster/proptree.py` | yes (imported by module path) |
| `traminex.diss` | `weighted_pairwise_sum` | weightedcluster: `weightedcluster/_fallback.py`, `weightedcluster/_utils.py`, `weightedcluster/quality.py` | yes (imported by module path) |
| `traminex.disstree` | `DissTree` | weightedcluster: `weightedcluster/seqtree.py` | no |
| `traminex.disstree` | `DissTreeNode` | weightedcluster: `weightedcluster/seqtree.py` | no |
| `traminex.disstree` | `DissTreeSplit` | weightedcluster: `weightedcluster/seqtree.py` | no |
| `traminex.disstree` | `disstree` | weightedcluster: `weightedcluster/proptree.py` | yes (imported by module path) |
| `traminex.distances` | `pairwise` | weightedcluster: `weightedcluster/_seqdist.py` | no |
| `traminex.distances` | `pairwise_between_sets` | weightedcluster: `weightedcluster/_seqdist.py` | no |
| `traminex.format` | `STSList` | weightedcluster: `weightedcluster/proptree.py` | yes (imported by module path) |
| `traminex.format` | `seqdef` | weightedcluster: `weightedcluster/proptree.py` | yes (imported by module path) |
| `traminex.seqformat` | `seqformat` | weightedcluster: `weightedcluster/seqclustname.py` | yes (imported by module path) |
| `traminex.seqtree` | `seqtree` | weightedcluster: `weightedcluster/proptree.py` | yes (imported by module path) |
| `traminex.sequences` | `_selected_sequence_ids` | weightedcluster: `weightedcluster/fuzzy.py` | no |
| `traminex.visualization` | `state_legend` | weightedcluster: `weightedcluster/fuzzy.py` | yes (imported by module path) |
| `traminex.visualization.palette` | `ensure_cmap` | weightedcluster: `weightedcluster/fuzzy.py` | no |
| `traminex.visualization.series` | `select_index_rows` | weightedcluster: `weightedcluster/fuzzy.py` | no |
| `traminex.visualization.ticks` | `apply_time_axis` | weightedcluster: `weightedcluster/fuzzy.py` | no |

## Weighted representative quality and tree metadata

`py_seqplot.ggseqrfplot` uses the R² and F returned by the root `seqrf` API
in its caption. Both `dissrf` and `seqrf` weight the total distance to the
global medoid by the same normalized case weights as the residual. TraMineR
2.2-14 uses an unweighted total. With every twentieth MVAD case from 1 to
700, columns 17–40, raw Hamming distance, four groups, and the original row
order, the Python caption gives R² = 0.40 and F = 6.86. R gives 0.41 and
7.04. With unit weights both give 0.17 and 2.07. The sibling owns its
caption policy.

Sequence weights and case IDs returned by `STSList` are read-only. To update
either vector, assign a complete replacement. Validation runs before the
stored population changes. Subsets retain their own metadata. On 100,000
IDs in the November candidate, construction took 0.089 s for integers,
0.092 s for text and 0.474 s for decimal-valued floats.

Weightedcluster's property-tree mapping copies `DissTreeSplit.info`. Its
`_rule_bounds` key is internal formatting metadata for exact rule endpoints.
Public split statistics are independent of this key.

## Behaviour changes to listed objects

- **2026-11-27 — `STSList` case IDs and weights are read-only and validated on every assignment
  (`15591634`; entry added on 2026-12-06).** `STSList.ids` returns a read-only list
  (`traminex/_readonly.py`) and `STSList.weights` a read-only array over the stored bytes
  (`np.frombuffer`). The data descriptors `_CaseIDs` and `_CaseWeights` in
  `traminex/sequences.py` validate every assignment, including one made with
  `object.__setattr__`. An edit in place now raises `TypeError` ("this stored vector is read-only;
  assign a new vector to change it") for the IDs and `ValueError` ("assignment destination is
  read-only") for the weights; a replacement is validated before the stored population changes,
  as described under "Weighted representative quality and tree metadata". Three consumer tests used
  the routes this closes, each to build an invalid object for a guard of its own: py_seqplot's
  `tests/test_series_helpers.py` (`source.ids[1] = "1"`) and `tests/test_ggseqfplot.py`
  (`object.__setattr__(seqdata, "weights", weights)`), and weightedcluster's
  `tests/test_r_parity_weightedcluster_2_0_phase1.py` (`seq.weights[0] = 9`). Under the owner's
  rule of 2026-12-06 the siblings adapt their tests; the sibling is not changed from this
  repository.

- **2026-11-27 — `dissrf` and `seqrf` statistics at extreme distance scales (`20927136`,
  `3e70f977`; branch `repair/second-verification-20261127`, merged into `master` on 2026-12-06).**
  With `squared=True`, R², F and the p-value are now returned for distances whose squares leave
  binary64's range: on two pairs at distance s and cross distance 9s with k = 2, R² = 161/163,
  F = 161 and p = 0.006153904596041968 at s = 2^-600, 1 and 2^520, where the former code gave NaN
  at 2^-600 and an `IndexError` at 2^520. An F beyond binary64 is reported as `inf` with its
  representable upper tail. The powered costs widen to long double only when a binary exponent
  times the power reaches 1,000, and the MDS axis removes a common binary scale only when it
  reaches 450. Medoids are now chosen by comparing the centred costs at the precision
  `disscenter` returns, without first converting them to binary64. Known consumer:
  py_seqplot's `ggseqrfplot` reads R² and F from `seqrf` for its caption.

- **2026-11-27 — last-bit changes at ordinary scales in `dissrf`/`seqrf`, `seqmeant(serr=True)` and weighted
  CHI2 (`98bcb3d6`, `187f3702`, `20927136`, `3e70f977`; entry added on 2026-12-06 from the supervision
  review of that date).** `dissrf` and `seqrf` now sum the total and within-group costs together exactly
  (`math.fsum`), take R² and F from that explained cost, and take the p-value from the survival function
  (or, when the tail exceeds 0.5, from one minus the distribution function, as R does). R computes `1 - residual/total` and F from R²,
  which loses accuracy when R² is small. In four unweighted cases the new R² and F were correctly rounded
  (7 of 8 values; the eighth 1 ulp away), where R and the former code were up to 204 ulps away. Unweighted
  R², F and p are therefore no longer bit-identical to TraMineR 2.2-14: relative differences reached
  3.1e-14 for R² and F and 2.6e-15 for p, and 5.3e-13 for an R² of 0.000165. `seqmeant` with `serr=True`
  now sums in long double at every scale, as R's `sum()` does on x86-64. Its values moved by up to 4 ulps,
  and agreed with R in 93 of 120 cells, against 81 before. Weighted CHI2 distances moved by up to 2 ulps.
  On 892 calls of the kinds the siblings make, with ordinary inputs, no other result changed.
  Known consumers: py_seqplot's `ggseqrfplot` prints R² and F to two decimals, and `ggseqmtplot` plots
  `seqmeant(serr=True)`. Neither display changes unless a value sits at a rounding boundary. No sibling's
  package code requests CHI2. Evidence: the supervision repository's
  `docs/TRAMINEX_REPAIR_REVIEW_2026-12-06.md`.

- **2026-11-23 — `dissassoc` sums as R does (TX-FIX-20261122-021, reviewer item G7-02; run
  traminex-fix-20261122T152121Z).** `diss.dissassoc` computes group sizes, the weight total,
  weighted means and residual sums with R's long-double `sum()` and `mean()`. Values change in
  the last bits toward R's (group table) and by up to 1.6e-11 relative (Bartlett, through its
  logarithms); in the 2026-11-24 comparison, all 36 group tables and 34 of 36 statistic records were bit-identical to R. Two replicate-weight Bartlett statistics differed by 37 and 23 ulps (relative differences 8.21e-15 and 5.10e-15). Known consumer:
  weightedcluster's `proptree.py` and `seqtree.py` read `stat` p-values and the group table; the
  change is below any reported precision except where a p-value sits exactly at a threshold. The
  sibling is not changed from this repository.

- **2026-11-23 — `disstree` sums weights in long double (TX-INT-20261122-031; run
  traminex-fix-20261122T152121Z).** `disstree.disstree` computes the population total and each
  node's `n` as R does (long-double sums, as its split search already did). Results change only
  where the double and long-double sums of the weights differ, as in the audit's weights
  9.5e15, 1, 1, 499999999999998.0625, 1, 1 (root `n` 1e16 became R's 10000000000000002 and the
  spurious split went). Known consumer: weightedcluster's `proptree.py` calls `disstree`; with
  ordinary weights the sums agree to the last bit (the 1,199 tree tests, among them R goldens with
  weights, are unchanged). The sibling is not changed from this repository.

- **2026-11-23 — `weighted_pairwise_sum`: docstring orientation corrected, behaviour unchanged
  (TX-INT-20261122-038; run traminex-fix-20261122T152121Z).** `diss.weighted_pairwise_sum` sums
  the upper triangle `w_i * w_j * D[i, j]`, as its formula says; its docstring now states that R's
  `tmrWeightedInertiaDist` sums the lower triangle, which equals `weighted_pairwise_sum(D.T)`.
  Results are unchanged for every input (tests/test_weighted_pairwise_sum_orientation.py checks
  asymmetric and symmetric matrices against R's raw sums). Known consumer: weightedcluster passes
  symmetric matrices (`_utils.py:154`), for which both orientations agree. The sibling is not
  changed from this repository.

- **2026-11-23 — `dissassoc` checks its weights at entry (TX-INT-20261122-036, -037; run
  traminex-fix-20261122T152121Z).** `diss.dissassoc` checks the weights' length before dropping
  cases with a missing group, and on the replicate paths refuses a negative or non-finite weight
  with "weights must be finite and non-negative" instead of NumPy's repeat error (both are
  `ValueError`). Known consumer: weightedcluster's `proptree.py` and `seqtree.py` pass valid
  weights; the result of its replicate call is identical before and after, and only the message
  for negative weights changes (direct probe,
  `probes/consumers/wc_proptree_dissassoc.{py,before.out,after.out}`). The sibling is not changed
  from this repository.

- **2026-11-23 — `seqformat` selectors, subset labels and SPELL windows (TX-INT-20261122-070,
  -071, -072, TX-FIX-20261122-013; run traminex-fix-20261122T152121Z).** `seqformat` accepts
  NumPy integers as `var`, `pvar`, `covar`, `id` and `begin`; an STS subset of an `STSList`
  keeps each column's time (labels `T12`, `T13` and start 12 for columns 3 and 4 of an object
  starting at 10, as R names them); from SPELL a fractional `limit` is refused and a
  `fillblanks` gap is filled up to the window's end; `STS_to_TSE` refuses `time_col` "id" or
  "state". Known consumer: weightedcluster's `seqclustname.py` converts an `STSList` to SPS
  without `var`; its output is identical before and after (direct probe,
  `probes/consumers/wc_seqclustname_seqformat.{py,before.out,after.out}` in the run root). The
  sibling is not changed from this repository.

- **2026-11-23 — `seqdef` input forms (TX-INT-20261122-062, TX-FIX-20261122-011, -012; run
  traminex-fix-20261122T152121Z).** `format.seqdef` refuses a fractional `start` (it truncated
  it), reads a one-dimensional array or list of strings as one column, as R reads a character
  vector, and reads SPS rows given as a list of lists. Known consumer: weightedcluster's
  `proptree.py` passes `np.asarray(seqdata)` with `weights` and `cnames` and no `start`; for a
  data frame (two-dimensional) the object is identical before and after, and a one-dimensional
  array of strings, refused before, is now one column (direct probe,
  `probes/consumers/wc_proptree_seqdef.{py,before.out,after.out}`). The sibling is not changed
  from this repository.

- **2026-11-22 — `pairwise` refuses padded or empty `norm` spellings (TX-INT-20261122-058; run
  traminex-fix-20261122T152121Z).** For TWED, OMslen, OMspell, OMloc and OMstran,
  `distances.pairwise` now refuses `" maxdist "` and `""`, as `seqdist` does; case variants and
  every accepted spelling keep their meaning. Known consumer: weightedcluster's `_seqdist.py`
  passes `norm=` only as `None`, `"length"` or `"maxlength"` (`_seqdist.py:497-521`), so it is
  unaffected. The sibling is not changed from this repository.

- **2026-11-22 — `pairwise_between_sets` releases the square on fallback routes
  (TX-INT-20261122-004; run traminex-fix-20261122T152121Z).** Routes outside the rectangular
  OM/LCS/explicit-DHD route now return an array that owns its `nA x nB` block instead of a view
  of the stacked square; values are unchanged (copies). Known consumer: weightedcluster's
  `_seqdist.py` calls it for DHD, OM and LCS (already rectangular, unchanged) and OMSPELL
  (`_seqdist.py:582-585`), whose result no longer retains the square. The sibling is not
  changed from this repository.

- **2026-11-22 — splitting by a separator that matches the empty string (TX-INT-20261122-011,
  TX-FIX-20261122-003; run traminex-fix-20261122T152121Z).** `seqdef` and `seqformat` split
  one-column compressed data as R's `strsplit` does; only a separator whose regular
  expression matches the empty string (such as `"|"`, `"-?"`) changes: no empty state or
  spurious void any more. Known consumers: weightedcluster's `seqclustname.py` converts an
  `STSList` to SPS and `proptree.py` passes `np.asarray(seqdata)` to `seqdef`; neither sets
  `stsep`, and the default `"-"`/`":"` separators split as before. The siblings are not changed
  from this repository.

- **2026-11-22 — `dissassoc` counts exact permutation ties (TX-INT-20261122-007; run
  traminex-fix-20261122T152121Z).** `diss.dissassoc` sums each group's members in sorted order,
  as R does, so group-preserving permutations reproduce the observed statistics and count
  under `t >= t0`; p-values of the `"diss"`, `"group"`, `"permute"` and unweighted tests can rise
  slightly (they were biased downward). `"replicate"`, `"rounded-replicate"` and
  `"random-sampling"` are unchanged. Known consumer: weightedcluster's `proptree.py` calls it
  with `"replicate"` (line 256) and `"random-sampling"` (line 293), which are unaffected, and at
  line 1112 with the caller's scheme, where a `"diss"`, `"group"` or `"permute"` choice can see
  the corrected p-values. The sibling is not changed from this repository.

- **2026-11-22 — asymmetric `prox` with duplicated rows (TX-INT-20261122-014; run
  traminex-fix-20261122T152121Z).** `distances.pairwise` (and `seqdist`) with `method="NMS"` or
  `"SVRspell"` and an asymmetric `prox` evaluate distinct sequences in first-occurrence order,
  as TraMineR does, so duplicated rows get identical distances. Symmetric or absent `prox`
  is unaffected. Known consumers: weightedcluster's `_seqdist.py` and py_seqplot's sources
  never pass `prox` (text search of both package sources), so they are unaffected. The
  siblings are not changed from this repository.

- **2026-11-22 — double states are named as R names them (TX-INT-20261122-016; run
  traminex-fix-20261122T152121Z).** `seqdef` and `seqformat` render a double-valued state with
  R's `as.character` (15 significant digits, fixed notation unless scientific is shorter):
  values at or beyond 1e15 and small values change their text (`3e-04`, not `0.0003`), and
  distinct 16-digit values no longer merge. Integral doubles below 1e15 and integers keep
  their text (`1.0` is `"1"` as before). Known consumer: weightedcluster's `proptree.py` calls
  `seqdef(np.asarray(seqdata))`; for data of state labels or small integral codes nothing
  changes. The siblings are not changed from this repository.

- **2026-11-22 — narrow storage and added codes (TX-INT-20261122-005; run
  traminex-fix-20261122T152121Z).** `STSList` keeps the caller's integral dtype; where an
  analysis adds a code that dtype cannot hold (an external marker folded into the alphabet,
  `seqgen_missing`'s markers, a phantom missing state in `seqidegrad`), it now widens its own
  copy instead of raising `OverflowError`. Objects in `int64` storage, which `seqdef` and the
  builders produce, behave as before. Known consumers: py_seqplot's `_series.py` and
  weightedcluster's `fuzzy.py` rebuild `STSList` objects from the provider's own `int64` data,
  so they are unaffected (no narrow dtype appears in their sources). The siblings are not
  changed from this repository.

- **2026-11-22 — one row-identity rule: R's text joins Python's (TX-INT-20261122-002, -028,
  -072, reviewer item G2-04; run traminex-fix-20261122T152121Z).** `STSList` (also imported as
  `format.STSList`), `seqdef`, `seqformat` and every other constructor or `.ids` assignment
  now also refuse IDs that collide in R's `as.character` text (`[1.0, "1"]`, `[True, "TRUE"]`,
  `[0.1 + 0.2, 0.3]`, `[100000.0, "1e+05"]`), which the 2026-11-17 rule accepted; live R
  refuses each of them. NumPy scalar IDs become the equal Python scalars (`numpy.int64(1)`
  becomes `1`, with the same `str`), so `seqformat(SPELL -> STS)` IDs serialize to JSON. A
  one-column array or list of compressed sequences without row labels gets R's
  `"[1]"`, `"[2]"`, ... from `seqdef` and `seqformat`, as R's `seqdecomp` gives, where it got
  no IDs; a data frame keeps its index. `STS_to_SPELL` is unchanged. Measured with direct
  probes of the siblings' calls (`probes/consumers/p_A2_ids_consumers.py` in that run):
  py_seqplot's `_series.py` rebuild (`list(seqdata.ids)`), row subset and `str(id)` spell
  join give the same objects and 4 joined rows for 4 spells with integer, text, mixed and
  absent IDs; weightedcluster's `seqclustname.py`/`fuzzy.py` ID subsets are unchanged;
  `proptree.py`'s `seqdef(np.asarray(seqdata))` is unchanged for a table of state columns
  and labels a one-column array of compressed sequences `"[1]"`, `"[2]"` (it had no IDs), so
  the index built at `proptree.py:558` holds those labels instead of a range. An object whose
  IDs collide in R's text can no longer be built, so a consumer cannot receive one. The
  siblings are not changed from this repository; adoption is the owner's decision.

- **2026-11-17 — canonical row IDs and dense cross distances.** `STSList`
  (including `format.STSList` and `seqdef`) now rejects missing, duplicate-value
  and duplicate-Python-text IDs. Types/order remain intact; repeated internal
  selections make unique suffixes. `id=[1, "1"]` is refused. py_seqplot still
  needs its own join-key/cardinality repair; its plotting defect is not closed
  by this provider change. `pairwise_between_sets` now computes a genuine dense
  rectangle for the OM/LCS/explicit-DHD routes in `DISTANCES.md`, preserving
  A-to-B direction even for small accepted asymmetries and repeated rows.
  Explicit-cost DHD uses bounded NumPy reductions instead of a Python pair
  callback, also through the native dispatcher. Weightedcluster's HAM adapter
  uses this route; its separate CLARA full quality matrix remains its own cost.
  Package version and 226 root exports remain unchanged. New package bytes and
  a private module require a new weightedcluster content commitment; py_seqplot
  and flexscanx require coordinated Git-pin updates. Consumer adoption and
  family acceptance remain pending the owner's decision. No sibling is changed
  by this repair branch.

- **2026-10-23 — `pairwise`'s TWED warning for an indel vector has R's text (batch 16;
  TX-REP-20261023-008).** With `method="TWED"` and one indel cost per state,
  `distances.pairwise` (and `seqdist`) still use the largest cost and warn; the
  `UserWarning` now reads " [!!] indel vector not supported by the chosen method,
  max(indel) used instead!", R's message (`seqdist.R:301-305`), instead of "TWED does
  not support an indel vector; max(indel) is used". Recorded in `CHANGELOG.md`. Known
  consumer: weightedcluster's `_seqdist.py` passes a numeric indel only for OM and
  OMSPELL, so it does not meet this warning, and none of its warning filters names the
  old text. The sibling is not changed from this repository.
- **2026-10-23 — `select_index_rows` takes a unique prefix of `sample_meth` (batch 15;
  TX-REP-20261023-007).** `visualization.series.select_index_rows` keeps its name and
  signature; `sample_meth` also accepts a unique prefix of `"systematic"` or `"random"`
  (`"sys"`, `"r"`), as R's `plot.stslist` reads it with `match.arg`; other values are
  refused as before. Recorded in `CHANGELOG.md`. Known consumer: weightedcluster's
  `fuzzy.py` passes its own `sample_meth` through; full names behave as before. The
  sibling is not changed from this repository.
- **2026-10-23 — `JSD_TRANS`'s `eps` defaults to 0 (batch 15; review M-2 of
  TX-AUD-20261010-095).** `distances.pairwise` (and `seqdist`) keep their names and
  signatures; `method="JSD_TRANS"` without `eps` now gives the Jensen–Shannon
  divergence itself, where the default `1e-12` inside the logarithm made it up to about
  2e-12 smaller (`ln 2` minus 2.0e-12 for disjoint transitions). Recorded in
  `CHANGELOG.md`. Known consumers: none uses `JSD_TRANS` (weightedcluster's and
  py_seqplot's package sources name it nowhere).
- **2026-10-23 — `dissassoc` with a zero total weight (batch 15; TX-AUD-20261010-096).**
  `diss.dissassoc` keeps its name and signature. With weights that sum to 0 it returns
  R's floating-point results (the Total row's discrepancy and the statistics NaN), where
  Python's float division raised `ZeroDivisionError`. Recorded in `CHANGELOG.md`.
  Known consumer: weightedcluster's `proptree.py` calls `dissassoc` for its tree
  tests and adjustment; a call with all-zero weights now gives NaN statistics instead
  of an exception. Other inputs are unaffected. The sibling is not changed from this
  repository.
- **2026-10-23 — `STSList` refuses equal missing and void texts; `seqformat`'s
  STS output from a table has `seqdef`'s labels and colours (batch 14;
  TX-AUD-20261019-042, TX-AUD-20261019-035).** `sequences.STSList` (also
  imported as `format.STSList`) refuses an `nr` text equal to its `void` text
  ("'nr' and 'void' must be distinct character markers"), as `seqdef` does;
  it built such an object, whose missing and void cells could not be told
  apart. `seqformat` from a table to STS gives the states `seqdef`'s labels
  and colours, the missing marker `missing_color` and void white, where the
  result had none. Recorded in `CHANGELOG.md`. Known consumers: py_seqplot's
  `_series.py` rebuilds a derived object with `nr=str(seqdata.nr)` and
  `void=str(seqdata.void)`, which is unchanged for objects from `seqdef` and
  the builders (their markers are `*` and `%` by default); for a hand-built
  object whose markers are both `None`, both become the text `"None"`, and the
  rebuild that was accepted is now refused. weightedcluster's `proptree.py`
  checks the type and calls `seqdef`, which already refused equal markers, and
  its `seqclustname.py` converts an `STSList` to SPS, which the labels change
  does not touch. Both marker representations of an object now give the same
  `seqformat` output (STS, DSS and SPELL from an `STSList`) and the same
  `STS_to_SPELL` output with `right` (TX-REP-20261023-003): an object declaring the
  missing marker's text in its alphabet beside an external code had that marker
  written `<NR>`. py_seqplot calls `STS_to_SPELL` without `right`, which read the
  object this way already, and weightedcluster's SPS output was already the same.
  The siblings are not changed from this repository.
- **2026-10-23 — time ticks and labels (batch 13; TX-AUD-20261011-067).**
  `visualization.ticks.apply_time_axis` keeps its name and signature but now
  puts a tick at every `xtstep`-th position from the first (plus the last with
  `tick_last`), as R's plots do, where it showed at most 10 evenly spaced ticks;
  each tick gets its label, and, as R's `axis()`, a label that would come closer
  than the width of an "m" to the last one drawn is left out when the axis is
  drawn, so the labels shown depend on the figure's size. `max_labels` no longer
  limits the labels. Recorded in `CHANGELOG.md`. Known consumer: weightedcluster's
  `fuzzy.py` calls `apply_time_axis(ax, seqdata, length)` for its fuzzy index
  plot, which now shows R's tick grid (for example 1, 7, ..., 67 with
  `xtstep=6` on 72 positions, and every position with the default step) and
  only the labels that fit. The sibling is not changed from this repository.
- **2026-10-22 — normalized OMloc, OMspell and TWED distances, OMspell's spell costs
  and the NMS family (batch 10 and the owner's decision on gmean;
  TX-REP-20261021-003 to -005, TX-REP-20261022-001 to -003, TX-AUD-20261019-029,
  -030).** `pairwise` gives OMloc, OMspell and TWED `maxdist` and `YujianBo`
  values with a corrected bound, so they no longer exceed 1 and differ from R's
  where R's bound was too small; `gmean` keeps R's bound (owner decision).
  OMspell refuses data whose spell indel cost would be negative (`tpow` below 0
  with a large `expcost`). Raw distances change only in the last bits, now R's
  (spell-length powers, the NMS-family sums), and where R's NMS-family counts
  overflow, which now give finite distances. Recorded in `CHANGELOG.md`. Known
  consumer: weightedcluster's `_seqdist.py` maps its OMSPELL metric to
  `norm="maxlength"` or `"none"`, which the bound changes do not touch; it can
  see the last-bit raw changes and the new refusal.
- **2026-10-21 — `STS_to_SPELL` reads the object as it is (TX-AUD-20261019-014).**
  As TraMineR's internal `STS_to_SPELL`, it keeps a spell of trailing
  nonresponse cells (an object built with `seqdef(..., right=None)`); it used to
  re-run `seqdef(right="DEL")` first and drop them. `STS_to_SPELL(x, right="DEL")`
  and `seqformat(x, to="SPELL")` give the previous output. Objects without
  trailing nonresponse are unaffected. Recorded in `CHANGELOG.md`. Known consumer
  affected: py_seqplot's `_series.py` (the ggseqiplot data builder) calls
  `STS_to_SPELL(seqdata, with_missing=True)` to reproduce R's
  `seqformat(seqdata, to = "SPELL")`, which drops trailing missing cells; for
  such an object it now receives the trailing missing spell, and adding
  `right="DEL"` to that call keeps R's output. The sibling is not changed from
  this repository; the owner is told (batch-8 review I-4).
- **2026-10-21 — reference direction with asymmetric costs (TX-AUD-20261019-009).**
  `pairwise(ref_sets=)` and `pairwise_between_sets` return d(first-set row,
  second-set row) with an asymmetric substitution matrix on every route, as R's
  `refseq=list(a, b)` and `seqdist` do; the void route of `pairwise(ref_sets=)`
  and a second set repeating a row of the first gave the other direction.
  Symmetric costs are unaffected. Recorded in `CHANGELOG.md`.
- **2026-10-19 — default alphabet in R's order (owner decision).** `seqdef` and
  `seqformat` (and every other constructor) now order the states of an
  alphabet they derive as R's `seqdef` does: by numeric value when every state
  is an R number, R's collation otherwise. Before, the states kept their order
  of first appearance. A consumer that relied on that order (state codes,
  per-state rows, colours by position) gets R's order instead; passing
  `alphabet=` to `seqdef` keeps any specific order. `seqformat` takes no
  `alphabet=`: pass its result to `seqdef(x, alphabet=[...])`, which keeps
  every cell and marker. Recorded in `CHANGELOG.md`.
- **2026-10-17 — `STS_to_SPELL` labels spells with the object's ids (TX-AUD-20261010-017,
  `5b3938a0`; added here 2026-11-07).** As R's `STS_to_SPELL`, the `id` column holds the
  object's ids (R's row names) where it held row positions. Known consumer: py_seqplot's
  `_series.py` matched spells to rows by position, so against this traminex `ggseqiplot` of an
  object with ids drew a blank plot without error and `ggseqrplot`'s index panel collapsed
  (measured by the supervision repository on 2026-11-02). py_seqplot matches the ids since
  its release commit of 2026-11-07 (`f370c13f`).
- **2026-10-13 — `pairwise(method="DHD")` validates explicit costs (`9ac62e0d`; added here
  2026-11-07).** With explicit costs, DHD refuses non-finite values, as R's DHD stops.
  `pairwise(method="HAM")` and `seqdist` still accept an `Inf` cost for an unused state, as R's
  HAM does. Known consumer: weightedcluster's `_seqdist.py` routed HAM through DHD, so four of
  its tests failed against this traminex (measured 2026-11-02).
- **2026-09-22 — R's text for the asymmetric-cost warning (`df708c99`; added here
  2026-11-07).** The `UserWarning` for an asymmetric substitution matrix reads
  "Non-symmetric substitution cost matrix!", R's message. Known consumer: six of
  weightedcluster's tests matched the older wording (measured 2026-11-02).

These three were made after the siblings' last tested commit (`6e76440b`) and before this list
began; the supervision repository found them by running the siblings against the current
traminex. One more change reaches a consumer through the public API, so it is outside the
table: `dissmfacw` gives NaN for a term that adds no rank to the design (`3a3a5149`,
2026-10-17; a `DIVERGENCE` row of `docs/API_PARITY_DECISIONS.csv`), where R gives a finite
value of an arbitrary direction; weightedcluster's `clustassoc` is built on it.
