# Golden generation: what R does in the cases of the integrated audit of 2026-11-22
# (findings TX-INT-20261122-NNN; repair run traminex-fix-20261122T152121Z). One record per
# observable, in long form, so each repair's regression test reads R's own value:
#
# - 016: R's as.character of double states (seqdef's alphabet and sequences).
# - 013: OMstran with an asymmetric substitution matrix (R orders the transition alphabet by
#   collation of the joined state labels, seqdist-OMstran.R:63-67, 126-139).
# - 014: NMS and SVRspell with an asymmetric prox on data with a duplicated row.
# - 015: NMS with a length-1 kweights (R recycles it, seqdist.R:265-268).
# - 011: seqdecomp and seqdef with separators whose regular expression matches the empty
#   string.
# - 012: R's stops for seqpolyads roles with and without weights, or with different nr texts.
# - 019: seqecreate with Date and POSIXct timestamps (R uses as.double of the timestamp).
# - 017: factor() levels and codes of one-kind grouping vectors.
# - 024: seqrep.grp with weighted = FALSE (R forwards it to seqdist).
# - 025, 026: seqCompare when one object has missing cells, and when the state orders differ.
# - 027: SPELL to STS with tmin when a spell starts before the window (R errs or drops it).
# - 003: within-set distances with costs asymmetric below R's warning tolerance.
# - 018: seqcost FEATURES with a two-level factor declared asymm or symm.
# - 060: an ordratio feature (ranked by daisy), read from seqcost FEATURES's cost matrix.
# - G4B-02: seqcost's miss.cost vector recycled (or refused) over the missing state's costs.
# - G4B-03: seqcost FEATURES when no feature compares some pair of states (R stops).
# - 057: HAM and OM with a substitution matrix larger than the alphabet (R stops).
# - 064: OMstran transindel="prob" with one distinct sequence.
# - 056: refseq index after a repeated row, and SVRspell's root of a rounding-negative square.
# - G1-OQ1: seqprecstart with an NA placeholder in state.order.
# - 039: R's reader of long hexadecimal state text, beside the exact values.
# - 062, G1-08: seqdef's fractional start, and plain character vectors (one column).
# - 065: two seqdef marker cases R leaves invalid (an NA cell beside missing = "99"; left = gaps).
# - 055: an alphabet entry spelled like the nr marker and used by no cell.
# - G2-13: SPELL to STS gap filling against the window width (limit 10, 10.5, 11; a gap past the window).
# - 071: column names of an STS subset of an object starting at 10.
# - G2-06: a data frame mixing a numeric and a character column (as.matrix pads the numbers).
# - 074: group.p labels for 1,277 two-group splits and a weighted case.
# - 073: seqtab with weights whose double sums break a long-double tie.
# - 075: numeric state arguments on a digit-text alphabet; seqindic's "Develop".
# - 032, 034, 035, 040, G6-06: R defects behind the area E records (seqpolyads a = 2 blocks,
#   seqfposend on single spells, seqfind on joined text, seqtab of length 1, indicators on
#   single spells and seqlogp with with.missing on clean data).
# - Controls for those records, where R computes the same rows correctly.
# - 041: dissvar inputs R accepts and traminex refuses (short weights, a non-square matrix).
# - 038: tmrWeightedInertiaDist on an asymmetric matrix (internal C routine; raw sums).
# - 031: disstree with weights whose double sum differs from R's long-double sum.
# - 008: disstree rules for a split break of 1/3 (printed with 5 digits).
# - TX-FIX-20261122-040: disstree rules for a split whose right side holds only missing values.
# - 054: disstree leaf labels and rules for a date and a date-time predictor.
# - 033: seqdomassoc with struct.zero = FALSE and an unobserved declared state (R drops v).
# - G7-02: dissassoc's group table and statistics with random weights (long-double sums).
# - 022: dissrf proportional groups with weights whose double cumulative sum overshoots.
# - 023: weighted dissrf whose group medoids are the global medoid (R's unweighted R2 total).
# - 006: seqemlt transition rates with weights and twice those weights.
# - 067: seqdiff with numeric group values that agree to 15 digits.
# - 069: seqMD with ch.sep = "%", the void marker's text.
# - 021: seqentrans and seqerules with event names that contain "-".
# - G8-05: seqefsub's parsing of str.subseq text (spaces, trailing commas).
# - 030: wtd.fivenum.tmr with equal weights of 2, beside fivenum.
# - 053: cells spelled like the nr marker, then HAM with with.missing = TRUE.
#
# Values are written with sprintf("%.17g"). Consumed by the regression tests named in each
# section. Fixed locale and message language: byte-identical fixtures from any shell.
stopifnot(nzchar(Sys.setlocale("LC_ALL", "C.UTF-8")), capabilities("ICU")); invisible(Sys.setLanguage("en")); icuSetCollate(locale = "root")
suppressMessages(library(TraMineR))
suppressMessages(library(TraMineRextras))
stopifnot(as.character(packageVersion("TraMineR")) == "2.2.14")
stopifnot(as.character(packageVersion("TraMineRextras")) == "0.6.9")

out_dir <- file.path("tests", "r_goldens")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

num <- function(x) paste(sprintf("%.17g", as.vector(x)), collapse = " ")
txt <- function(x) paste(ifelse(is.na(x), "NA", as.character(x)), collapse = " ; ")
rows <- character(0)
add <- function(case, key, value) {
  rows <<- c(rows, paste(shQuote(case, "cmd"), shQuote(key, "cmd"), shQuote(value, "cmd"), sep = ","))
}
refusal <- function(expr) {
  tryCatch({
    force(expr)
    stop("R did not refuse")
  }, error = function(e) conditionMessage(e))
}
quiet <- function(expr) suppressWarnings(suppressMessages(expr))

## 016: double states rendered by as.character (15 significant digits, R's notation).
float_cases <- list(
  merge16 = rbind(c(1234567890123456, 1234567890123457, 2), c(2, 1234567890123456, 1234567890123457)),
  small = rbind(c(3 * 1e-4, 1), c(1, 2)),
  integral_1e15 = rbind(c(5844883900700000, 1), c(1, 2)),
  mixed = rbind(c(0.1 + 0.2, 1e5, 123456), c(-2.5, 1e-15, 1/3))
)
for (case in names(float_cases)) {
  s <- quiet(TraMineR::seqdef(float_cases[[case]]))
  add(paste0("float_states_", case), "alphabet", txt(TraMineR::alphabet(s)))
  add(paste0("float_states_", case), "sequences", txt(TraMineR::seqconc(s)))
}

## 013: OMstran with asymmetric costs.
m13 <- rbind(c("c","a","b","b","a"), c("b","a","c","b","c"), c("b","c","b","b","a"),
             c("a","b","c","c","b"), c("b","c","a","b","c"))
s13 <- quiet(TraMineR::seqdef(m13, alphabet = c("b", "c", "a")))
sm13 <- matrix(c(0, 1.9, 0.6, 2.3, 0, 1.2, 0.7, 0.7, 0), 3, 3, byrow = TRUE)
for (transindel in c("constant", "subcost")) {
  for (previous in c(FALSE, TRUE)) {
    d <- quiet(TraMineR::seqdist(s13, method = "OMstran", sm = sm13, indel = 1, otto = 0.5,
                                 transindel = transindel, previous = previous))
    add(sprintf("omstran_asym_%s_previous%s", transindel, previous), "distances", num(d))
  }
}

## 014: asymmetric prox with a duplicated row.
s14 <- quiet(TraMineR::seqdef(rbind(c("A","A","B","B","C","A"), c("B","B","C","C","A","B"),
                                    c("C","A","B","C","A","B"), c("B","B","C","C","A","B"))))
prox14 <- matrix(c(1, 0.7, 0.1, 0, 1, 0.9, 0, 0, 1), 3, 3, byrow = TRUE)
for (method in c("NMS", "SVRspell")) {
  d <- quiet(TraMineR::seqdist(s14, method = method, prox = prox14, kweights = rep(1, 6)))
  add(paste0(tolower(method), "_asym_prox_duplicate"), "distances", num(d))
}

## 015: a length-1 kweights is recycled.
s15 <- quiet(TraMineR::seqdef(rbind(c("A","A","B","B"), c("A","B","A","B"))))
add("nms_kweights_length1", "distances", num(quiet(TraMineR::seqdist(s15, method = "NMS", kweights = 0.5))))

## 011: seqdecomp with separators that match the empty string.
for (sep in c("|", "-?", "x*")) {
  d <- quiet(TraMineR::seqdecomp(c("A|B", "C"), sep = sep))
  add(paste0("seqdecomp_sep_", sep), "dim", num(dim(d)))
  add(paste0("seqdecomp_sep_", sep), "cells", txt(t(d)))
}
d <- quiet(TraMineR::seqdecomp(c("A-B", "-C", "D-"), sep = "-"))
add("seqdecomp_control_dash", "dim", num(dim(d)))
add("seqdecomp_control_dash", "cells", txt(t(d)))
## 011: seqdef decompresses one-column data with the same strsplit rule.
for (sep in c("|", "-?")) {
  s <- quiet(TraMineR::seqdef(matrix(c("A|B", "C"), ncol = 1), stsep = sep))
  add(paste0("seqdef_stsep_", sep), "alphabet", txt(TraMineR::alphabet(s)))
  add(paste0("seqdef_stsep_", sep), "sequences", txt(TraMineR::seqconc(s)))
}

## 012: seqpolyads refuses roles with and without weights.
r1 <- quiet(TraMineR::seqdef(rbind(c("a","b","c"), c("b","b","a")), alphabet = c("a","b","c"), weights = c(1, 5)))
r2 <- quiet(TraMineR::seqdef(rbind(c("c","b","a"), c("a","a","b")), alphabet = c("a","b","c")))
add("seqpolyads_mixed_weights", "error", refusal(quiet(TraMineRextras::seqpolyads(list(r1, r2), T = 5, s = 7))))
r3 <- quiet(TraMineR::seqdef(rbind(c("c","b","a"), c("a","a","b")), alphabet = c("a","b","c"), nr = "#"))
add("seqpolyads_nr_mismatch", "error", refusal(quiet(TraMineRextras::seqpolyads(list(r2, r3), T = 5, s = 7))))

## 019: seqecreate takes as.double of the timestamps.
dates <- as.Date(c("2020-01-01", "2020-01-03"))
add("seqecreate_date", "sequence",
    txt(as.character(quiet(TraMineR::seqecreate(id = c(1, 1), timestamp = dates, event = c("a", "b"))))))
add("seqecreate_date", "as_double", num(as.double(dates)))
times <- as.POSIXct(c("2020-01-01 00:00:00", "2020-01-03 00:00:00"), tz = "UTC")
add("seqecreate_posixct_utc", "sequence",
    txt(as.character(quiet(TraMineR::seqecreate(id = c(1, 1), timestamp = times, event = c("a", "b"))))))

## 024: seqrep.grp forwards weighted to seqdist (seqrep-grp.R:30-35, through seqdist's formals).
grp_rows <- c(
  "CAAAAC", "CBAAAB", "BBAACC", "AABBCB", "BBBBAC", "CCCAAB", "BCCACA", "ACCAAA", "ACBBAB",
  "ACBAAC", "BBAABB", "BCCABB", "AABCAC", "BABCCB", "ACACCB", "CCACBA", "BCBBCB", "BAACCA",
  "BCAABB", "BBABCA", "CAACAC", "ABCCBA", "ACBACC", "CBCBBC"
)
grp_w <- c(
  2.3999999999999999, 2.4100000000000001, 0.34999999999999998, 1.23, 0.44, 0.73999999999999999,
  0.80000000000000004, 2.6000000000000001, 0.55000000000000004, 1.03, 1.5800000000000001,
  2.5800000000000001, 2.8999999999999999, 2.1800000000000002, 0.80000000000000004, 1.73,
  2.1800000000000002, 0.34999999999999998, 2.1000000000000001, 1.23, 1.8500000000000001,
  2.0699999999999998, 2.0699999999999998, 1.6599999999999999
)
grp_g <- c(
  "x", "y", "x", "y", "x", "y", "x", "y", "x", "y", "x", "y", "x", "y", "x", "y", "x", "y",
  "x", "y", "x", "y", "x", "y"
)
grp_seq <- quiet(TraMineR::seqdef(do.call(rbind, strsplit(grp_rows, "")), weights = grp_w))
for (cfg in list(list(name = "om_trate", args = list(method = "OM", sm = "TRATE")),
                 list(name = "chi2", args = list(method = "CHI2", step = 2)))) {
  stat <- quiet(do.call(TraMineRextras::seqrep.grp,
    c(list(grp_seq, group = grp_g, ret = "stat", weighted = FALSE), cfg$args)))
  for (lev in names(stat)) {
    tab <- as.matrix(stat[[lev]])
    add(paste0("seqrep_grp_unweighted_", cfg$name, "_", trimws(lev)), "SD", num(tab[, "SD"]))
    add(paste0("seqrep_grp_unweighted_", cfg$name, "_", trimws(lev)), "Q", num(tab[, "Q"]))
  }
}

## 025, 026: seqCompare stacks the larger group first with rbind.stslist, which compares
## the real alphabets (markers aside) and keeps the first object's alphabet unless the
## second's is longer (stslist-methods.R:111-119; seqCompare.R:143-155, 201).
cmp_a <- rbind(c("A","A","B","C","C","A"), c("A","B","B","A","A","A"), c("B","B","A","A","C","C"),
               c("A","A","A","B","B","B"), c("C","A","A","A","B","B"), c("A","B","C","A","B","C"))
cmp_b <- rbind(c("C","C","B","A","A","B"), c("B","C","C","C","A","A"), c("C","B","A","C","B","A"),
               c("C","C","C","B","B","A"))
sa <- quiet(TraMineR::seqdef(cmp_a, alphabet = c("A", "B", "C")))
sb <- quiet(TraMineR::seqdef(cmp_b, alphabet = c("C", "B", "A")))
sm26 <- matrix(c(0, 1, 5, 1, 0, 2, 5, 2, 0), 3, 3)
add("seqcompare_order_ab", "lrt", num(as.matrix(quiet(TraMineRextras::seqCompare(sa, sb, s = 0, method = "OM", sm = sm26, indel = 3, stat = "LRT")))))
add("seqcompare_order_ba", "lrt", num(as.matrix(quiet(TraMineRextras::seqCompare(sb, sa, s = 0, method = "OM", sm = sm26, indel = 3, stat = "LRT")))))
miss_a <- rbind(c("A","B","A"), c("A",NA,"B"), c("B","B","A"), c("A","A","A"), c("B","A","B"))
miss_b <- rbind(c("A","C","B"), c("C","C","B"), c("B","A","C"), c("A","B","C"))
ma <- quiet(TraMineR::seqdef(miss_a))
mb <- quiet(TraMineR::seqdef(miss_b))
add("seqcompare_missing_alphabet", "lrt",
    num(as.matrix(quiet(TraMineRextras::seqCompare(ma, mb, s = 0, method = "OM", sm = "CONSTANT", indel = 1, with.missing = TRUE, stat = "LRT")))))

## 027: SPELL to STS with tmin; spells starting one and two periods before the window.
for (b in c(1, 2, 3)) {
  sp <- data.frame(id = 1, begin = b, end = 5, status = "A")
  out <- tryCatch({
    r <- quiet(TraMineR::seqformat(sp, from = "SPELL", to = "STS", process = FALSE, tmin = 3, tmax = 8))
    paste0("sequence:", txt(as.character(unlist(r[1, ]))))
  }, error = function(e) paste0("error: ", conditionMessage(e)))
  add(paste0("spell_window_begin", b), "outcome", out)
}
for (e1 in c(1, 2)) {
  sp <- data.frame(id = c(1, 1), begin = c(1, 5), end = c(e1, 6), status = c("A", "B"))
  out <- tryCatch({
    r <- quiet(TraMineR::seqformat(sp, from = "SPELL", to = "STS", process = FALSE, tmin = 3, tmax = 8,
                                   fillblanks = "Z"))
    paste0("sequence:", txt(as.character(unlist(r[1, ]))))
  }, error = function(e) paste0("error: ", conditionMessage(e)))
  add(paste0("spell_window_fillblanks_end", e1), "outcome", out)
}

## 003: costs asymmetric below R's warning tolerance; R evaluates the distinct sequences in
## first-occurrence order, so identical rows get identical distances.
near <- matrix(c(0, 1 + 5e-8, 1, 0), 2, 2)
s03 <- quiet(TraMineR::seqdef(rbind(c("A","A"), c("B","B"), c("A","A")), alphabet = c("A", "B")))
for (m in c("OM", "HAM")) {
  d <- if (m == "OM") quiet(TraMineR::seqdist(s03, method = m, sm = near, indel = 4)) else
    quiet(TraMineR::seqdist(s03, method = m, sm = near))
  add(paste0("near_asym_within_", tolower(m)), "distances", num(d))
}
near3 <- array(rep(near, 2), dim = c(2, 2, 2))
add("near_asym_within_dhd", "distances", num(quiet(TraMineR::seqdist(s03, method = "DHD", sm = near3))))

## 018: seqcost FEATURES with a two-level factor marked as a binary feature (cluster::daisy).
s18 <- quiet(TraMineR::seqdef(rbind(c("A","B","C","D"), c("B","B","D","A"), c("C","D","A","B"), c("D","A","B","C")),
                              alphabet = c("A", "B", "C", "D")))
f18 <- data.frame(f = factor(c("a", "b", "b", "a")), x = 1:4)
for (kind in c("asymm", "symm")) {
  types <- list(); types[[kind]] <- "f"
  cst <- quiet(TraMineR::seqcost(s18, method = "FEATURES", state.features = f18, feature.type = types))
  add(paste0("features_two_level_", kind), "sm", num(cst$sm))
  add(paste0("features_two_level_", kind), "indel", num(cst$indel))
}

## 060: an ordratio feature is ranked (cluster::daisy, through seqcost FEATURES's cost matrix).
s60 <- quiet(TraMineR::seqdef(rbind(c("A","B","C","D"), c("D","C","B","A")), alphabet = c("A", "B", "C", "D")))
for (case in list(list(name = "distinct", x = c(10, 20, 40, 80)), list(name = "ties", x = c(10, 20, 20, 40)))) {
  cst <- quiet(TraMineR::seqcost(s60, method = "FEATURES", state.features = data.frame(x = case$x),
                                 feature.type = list(ordratio = "x")))
  add(paste0("gower_ordratio_", case$name), "sm", num(cst$sm))
}

## G4B-02: a miss.cost vector is recycled over the missing state's row and column
## (seqcost.R:267-270), or refused when its length does not divide them.
mc_seq <- quiet(TraMineR::seqdef(rbind(c("A","B","C","D"), c("B",NA,"D","A"), c("C","D","A","B"), c("D","A",NA,"C"),
                                       c("A","A","B","B")), alphabet = c("A", "B", "C", "D")))
mc <- quiet(TraMineR::seqcost(mc_seq, method = "TRATE", with.missing = TRUE, miss.cost = c(1, 2), miss.cost.fixed = TRUE))
add("miss_cost_recycled", "sm", num(mc$sm))
mct <- quiet(TraMineR::seqcost(mc_seq, method = "TRATE", with.missing = TRUE, miss.cost = c(1, 2), miss.cost.fixed = TRUE,
                               time.varying = TRUE))
add("miss_cost_recycled_time_varying", "sm", num(mct$sm))
add("miss_cost_recycled_time_varying", "dim", num(dim(mct$sm)))
add("miss_cost_length3", "error", refusal(quiet(TraMineR::seqcost(mc_seq, method = "TRATE", with.missing = TRUE,
                                                                  miss.cost = c(1, 2, 3), miss.cost.fixed = TRUE))))

## G4B-03: FEATURES with a pair of states that no feature compares (NA feature, zero weights).
s43 <- quiet(TraMineR::seqdef(rbind(c("A","B","C"), c("B","C","A")), alphabet = c("A", "B", "C")))
add("features_incomparable_na", "error",
    refusal(quiet(TraMineR::seqcost(s43, method = "FEATURES", state.features = data.frame(f = c(NA, 1, 2))))))
add("features_incomparable_zero_weights", "error",
    refusal(quiet(TraMineR::seqcost(s43, method = "FEATURES", state.features = data.frame(f = c(0, 1, 2), g = c(1, 2, 3)),
                                    feature.weights = c(0, 0)))))

## 057: HAM with a substitution matrix larger than the alphabet (R refuses it, as for OM).
s57 <- quiet(TraMineR::seqdef(rbind(c("A","B","C"), c("B","C","A"), c("C","A","B")), alphabet = c("A", "B", "C")))
big <- matrix(1, 4, 4); diag(big) <- 0
add("ham_oversized_sm", "error", refusal(quiet(TraMineR::seqdist(s57, method = "HAM", sm = big))))
add("om_oversized_sm", "error", refusal(quiet(TraMineR::seqdist(s57, method = "OM", sm = big, indel = 1))))

## 064: OMstran with transindel = "prob" when the data hold one distinct sequence.
om_out <- function(m) tryCatch(paste0("distances:", num(quiet(TraMineR::seqdist(
  quiet(TraMineR::seqdef(m, alphabet = c("A", "B"))), method = "OMstran", otto = 0.4, transindel = "prob",
  sm = "CONSTANT")))), error = function(e) paste0("error: ", conditionMessage(e)))
add("omstran_prob_one_distinct_length1", "outcome", om_out(matrix(c("A", "A", "A"), ncol = 1)))
add("omstran_prob_two_distinct_length1", "outcome", om_out(matrix(c("A", "B", "A"), ncol = 1)))
add("omstran_prob_one_distinct_length3", "outcome", om_out(rbind(c("A","B","A"), c("A","B","A"))))

## 056: two corrections of R that traminex makes. (a) refseq = index when an earlier row is
## repeated: R indexes the distinct sequences (seqdist.R:512-513), so it measures another
## reference; the true reference is the full matrix's column. (b) SVRspell's square root of a
## rounding-negative squared distance: R gives NaN, the distance is 0.
m56 <- rbind(c("a","b","c","a"), c("a","b","c","a"), c("c","b","b","a"), c("b","b","a","a"), c("a","a","c","c"))
s56 <- quiet(TraMineR::seqdef(m56, alphabet = c("a", "b", "c")))
for (meth in c("CHI2", "EUCLID", "OMstran")) {
  args <- list(seqdata = s56, method = meth)
  if (meth == "OMstran") args <- c(args, list(sm = "CONSTANT", otto = 0.5))
  full <- quiet(do.call(TraMineR::seqdist, args))
  ref <- quiet(do.call(TraMineR::seqdist, c(args, list(refseq = 3))))
  add(paste0("refseq_index_duplicate_", tolower(meth)), "r_refseq3", num(ref))
  add(paste0("refseq_index_duplicate_", tolower(meth)), "full_column3", num(full[, 3]))
}
s56b <- quiet(TraMineR::seqdef(rbind(strsplit("ABBBCCCD", "")[[1]], strsplit("DCCCABBB", "")[[1]]),
                               alphabet = c("A", "B", "C", "D")))
add("svrspell_rounding_negative", "distance12",
    num(quiet(TraMineR::seqdist(s56b, method = "SVRspell", tpow = 0.37, kweights = c(1, rep(0, 11))))[1, 2]))

## G1-OQ1: seqprecstart with an NA placeholder in state.order (states.check counts it as a
## state, so a non-comparable member of an equivalence class is not promoted without missing).
pm <- rbind(c("A","B",NA,"C","D"), c("E","E","A","B",NA), c("C","D","E","A","B"), c(NA,"A","B","C","D"))
ps <- quiet(TraMineR::seqdef(as.data.frame(pm)))
for (wm in c(FALSE, TRUE)) {
  add(paste0("seqprecstart_order_na_wm", wm), "costs",
      num(quiet(TraMineR::seqprecstart(ps, state.order = c("C","A","B","E",NA), state.equiv = list(c("D","C")),
                                       with.missing = wm))))
}

## 039: R's reader of hexadecimal state text, beside the exact values.
h39 <- paste0("0x1", strrep("0", 256), c("p-1024", "p-1023"))
add("hex_state_text", "values", num(as.numeric(c(h39, "0x0.8p1", "0x1p-1080", "0x1p1100"))))

## 062: seqdef keeps a fractional start as given (used only for labels).
add("seqdef_fractional_start", "start",
    num(attr(quiet(TraMineR::seqdef(data.frame(a = "A", b = "B"), start = 2.5)), "start")))

## G1-08: a plain character vector is one column; compressed text is decompressed.
s108c <- quiet(TraMineR::seqdef(c("A-B-C", "A-A")))
add("seqdef_character_vector_compressed", "seqconc", txt(as.vector(TraMineR::seqconc(s108c))))
add("seqdef_character_vector_compressed", "rownames", txt(rownames(s108c)))
s108s <- quiet(TraMineR::seqdef(c("A", "B", "A")))
add("seqdef_character_vector_single", "dim", num(dim(s108s)))
add("seqdef_character_vector_single", "cells", txt(as.vector(as.matrix(s108s))))
add("seqdef_character_vector_single", "rownames", txt(rownames(s108s)))

## 065: two seqdef marker cases R leaves invalid. (a) missing = "99" with a genuine NA cell: R
## keeps the NA, which is no factor level. (b) left = gaps = "X": R lists X twice.
s65a <- quiet(TraMineR::seqdef(data.frame(x = c("b", "a"), y = c(NA, "99"), z = c("a", "b")), missing = "99"))
add("seqdef_missing_code_with_na", "cells", txt(t(as.matrix(s65a))))
add("seqdef_missing_code_with_na", "levels", txt(levels(s65a[[2]])))
s65b <- quiet(TraMineR::seqdef(data.frame(t1 = c(NA, "A"), t2 = c("A", "B"), t3 = c(NA, "A"), t4 = c("B", "B")),
                               left = "X", gaps = "X"))
add("seqdef_shared_policy_state", "alphabet", txt(TraMineR::alphabet(s65b)))
add("seqdef_shared_policy_state", "cells", txt(t(as.matrix(s65b))))

## 055: an alphabet entry spelled like the nr marker and used by no cell. R lists it in
## alphabet() yet counts the missing cell under it in seqstatf (with.missing = FALSE).
s55 <- quiet(TraMineR::seqdef(data.frame(a = c("A", NA), b = c("B", "A"), c = c(NA, "A")),
                              alphabet = c("A", "B", "*")))
f55 <- TraMineR::seqstatf(s55)
add("seqdef_alphabet_entry_named_nr", "alphabet", txt(TraMineR::alphabet(s55)))
add("seqdef_alphabet_entry_named_nr", "statf_states", txt(rownames(f55)))
add("seqdef_alphabet_entry_named_nr", "statf_freq", num(f55$Freq))
add("seqdef_alphabet_entry_named_nr", "cells", txt(t(as.matrix(s55))))

## G2-13: SPELL to STS gap filling against the window width. R leaves a gap that ends on the
## window's last position empty at limit = 10 but fills it at limit = 11; at limit = 10.5 the
## matrix has 10 columns while the gap test compares with 10.5.
d213 <- data.frame(id = c(1, 1), b = c(1, 11), e = c(2, 11), s = c("A", "B"))
for (lim in c(10, 10.5, 11)) {
  x213 <- as.matrix(quiet(TraMineR::seqformat(d213, from = "SPELL", to = "STS", limit = lim, fillblanks = "Z")))
  add(paste0("spell_fillblanks_limit_", lim), "cells", txt(as.vector(x213)))
}
d213b <- data.frame(id = c(1, 1), b = c(1, 13), e = c(2, 13), s = c("A", "B"))
add("spell_fillblanks_far_limit_13", "cells",
    txt(as.vector(as.matrix(quiet(TraMineR::seqformat(d213b, from = "SPELL", to = "STS", limit = 13, fillblanks = "Z"))))))

## 071: STS subsets keep their column names (T10..T13 for start = 10).
s71 <- quiet(TraMineR::seqdef(rbind(c("A", "B", "C", "D"), c("B", "B", "C", "A")), start = 10))
add("sts_subset_labels_contiguous", "colnames",
    txt(colnames(quiet(TraMineR::seqformat(s71, from = "STS", to = "STS", var = c(3, 4))))))
add("sts_subset_labels_gapped", "colnames",
    txt(colnames(quiet(TraMineR::seqformat(s71, from = "STS", to = "STS", var = c(2, 4))))))

## G2-06: a data frame mixing a numeric and a character column. as.matrix.data.frame pads
## the numbers to a common width, so R's states are " 1", " 5" and "10"; the same texts
## given as characters give R's alphabet of the unpadded values.
add("seqdef_mixed_frame_padding", "alphabet",
    txt(TraMineR::alphabet(quiet(TraMineR::seqdef(data.frame(a = c(1, 5, 10), b = c("x", "y", "z")))))))
add("seqdef_mixed_frame_padding", "text_alphabet",
    txt(TraMineR::alphabet(quiet(TraMineR::seqdef(data.frame(a = c("1", "5", "10"), b = c("x", "y", "z")))))))

## 074: group.p's percentage labels: round(100 * prop.table(xtabs(weights ~ group)), 1).
## For N in 80, 200 and 1000 and k = 1..N-1 the groups are k "a" and N - k "b"; the
## record holds the "a" and "b" labels of each k in turn.
for (N in c(80, 200, 1000)) {
  labs <- unlist(lapply(seq_len(N - 1), function(k) levels(TraMineRextras::group.p(c(rep("a", k), rep("b", N - k))))))
  add(paste0("group_p_sweep_", N), "levels", txt(labs))
}
add("group_p_weighted", "levels",
    txt(levels(TraMineRextras::group.p(c("x", "y", "x", "z"), weights = c(0.1, 0.2, 0.3, 0.6)))))

## 073: seqtab with weights whose double sums break a tie that R's long-double sums keep
## (0.1 + 0.2 + 0.3 against 0.6).
s73 <- quiet(TraMineR::seqdef(rbind(c("B", "B", "B"), c("B", "B", "B"), c("B", "B", "B"), c("A", "A", "A")),
                              weights = c(0.1, 0.2, 0.3, 0.6)))
t73 <- attr(TraMineR::seqtab(s73, idxs = 0), "freq")
add("seqtab_weight_tie", "patterns", txt(rownames(t73)))
add("seqtab_weight_tie", "freq", num(t73$Freq))
add("seqtab_weight_tie", "percent", num(t73$Percent))
add("seqtab_weight_tie", "nbseq", num(attr(TraMineR::seqtab(s73, idxs = 0), "nbseq")))

## 075: numeric state arguments on a digit-text alphabet (R's %in% compares them as text),
## and seqindic's silent removal of "Develop" (seqindic.R:21).
s75 <- quiet(TraMineR::seqdef(rbind(c("1", "2", "3", "1"), c("2", "2", "3", "3"))))
add("numeric_state_args", "seqipos", num(quiet(TraMineR::seqipos(s75, pos.states = c(1, 2)))))
add("numeric_state_args", "seqintegr", num(quiet(TraMineR::seqintegr(s75, state = 1))))
add("numeric_state_args", "seqtrate", num(quiet(TraMineR::seqtrate(s75, sel.states = c(1, 2)))))
add("seqindic_develop", "columns_with_lgth", txt(colnames(quiet(TraMineR::seqindic(s75, indic = c("Develop", "lgth"))))))
add("seqindic_develop", "dim_alone", num(dim(quiet(TraMineR::seqindic(s75, indic = "Develop")))))

## 032: seqpolyads with a = 2 and n != T. R draws T random sequences per role but indexes
## them in blocks of n (seqpolyads.R:154, cj = n*(0:P-1)), so it pairs a role with itself.
r32a <- quiet(TraMineR::seqdef(matrix("a", 5, 4), alphabet = c("a", "b")))
r32b <- quiet(TraMineR::seqdef(matrix("b", 5, 4), alphabet = c("a", "b")))
set.seed(1)
p32 <- quiet(TraMineRextras::seqpolyads(list(r32a, r32b), a = 2, T = 20, s = 1))
add("seqpolyads_a2_blocks", "random_dist", num(p32$random.dist))
add("seqpolyads_a2_blocks", "observed_dist", num(p32$observed.dist))

## 034: seqfposend when every sequence is a single spell (R returns one value).
s34 <- quiet(TraMineR::seqdef(rbind(c("B","B","B","B"), c("B","B","B","B"), c("A","A","A","A"))))
add("seqfposend_single_spells", "values", num(quiet(TraMineR::seqfposend(s34, "B"))))
s34b <- quiet(TraMineR::seqdef(rbind(c("B","B","A","A"), c("A","B","B","B"), c("A","A","A","A"))))
add("seqfposend_single_spells", "control", num(quiet(TraMineR::seqfposend(s34b, "B"))))

## 035: seqfind compares '-'-joined text, so one state "a-b" matches the states a, b.
t35 <- quiet(TraMineR::seqdef(rbind(c("a","b"), c("a-b","a-b")), alphabet = c("a", "b", "a-b")))
r35 <- quiet(TraMineR::seqdef(rbind(c("a-b", NA)), alphabet = c("a", "b", "a-b"), right = "DEL"))
add("seqfind_joined_text", "match", num(TraMineR::seqfind(r35, t35)))
add("seqfind_joined_text", "target_text", txt(as.vector(TraMineR::seqconc(t35))))
add("seqfind_joined_text", "control", num(TraMineR::seqfind(quiet(TraMineR::seqdef(rbind(c("a-b","a-b")), alphabet = c("a", "b", "a-b"))), t35)))

## 040: seqtab of sequences of length 1 (R stops).
add("seqtab_length_one", "error", refusal(TraMineR::seqtab(quiet(TraMineR::seqdef(matrix(c("A","B","A"), ncol = 1))))))

## G6-06: indicators R cannot compute on valid input: every sequence a single spell, and
## seqlogp with with.missing = TRUE, prob = "freq", begin = "freq" on data without missing cells.
s66 <- quiet(TraMineR::seqdef(rbind(c("A","A","A"), c("B","B","B"), c("C","C","C"))))
for (m in c("TRATEDSS", "FREQ")) {
  add(paste0("single_spell_", m), "seqprecarity", refusal(quiet(TraMineR::seqprecarity(s66, method = m))))
  add(paste0("single_spell_", m), "seqinsecurity", refusal(quiet(TraMineR::seqinsecurity(s66, method = m))))
  add(paste0("single_spell_", m), "seqidegrad", refusal(quiet(TraMineR::seqidegrad(s66, method = m))))
}
add("seqlogp_with_missing_clean", "freq_freq", refusal(quiet(TraMineR::seqlogp(s34b, prob = "freq", begin = "freq", with.missing = TRUE))))
add("seqlogp_with_missing_clean", "trate_freq", num(quiet(TraMineR::seqlogp(s34b, prob = "trate", begin = "freq", with.missing = TRUE))))

## Controls for the area E records, where R computes the same rows correctly: seqpolyads with
## n = T; seqfposend and the single-spell indicators with one sequence that has a transition
## added; seqlogp without with.missing (no cell is missing).
r32c <- quiet(TraMineR::seqdef(matrix("a", 20, 4), alphabet = c("a", "b")))
r32d <- quiet(TraMineR::seqdef(matrix("b", 20, 4), alphabet = c("a", "b")))
set.seed(1)
add("seqpolyads_a2_blocks", "random_dist_n_equals_T",
    num(quiet(TraMineRextras::seqpolyads(list(r32c, r32d), a = 2, T = 20, s = 1))$random.dist))
s34c <- quiet(TraMineR::seqdef(rbind(c("B","B","B","B"), c("B","B","B","B"), c("A","A","A","A"), c("B","B","A","A"))))
add("seqfposend_single_spells", "with_transition_row", num(quiet(TraMineR::seqfposend(s34c, "B"))))
s66t <- quiet(TraMineR::seqdef(rbind(c("A","A","A"), c("B","B","B"), c("C","C","C"), c("A","B","C"))))
for (m in c("TRATEDSS", "FREQ")) {
  add(paste0("single_spell_", m), "seqprecarity_with_transition_row", num(quiet(TraMineR::seqprecarity(s66t, method = m))))
  add(paste0("single_spell_", m), "seqinsecurity_with_transition_row", num(quiet(TraMineR::seqinsecurity(s66t, method = m))))
  add(paste0("single_spell_", m), "seqidegrad_with_transition_row", num(quiet(TraMineR::seqidegrad(s66t, method = m))))
}
add("seqlogp_with_missing_clean", "freq_freq_without_missing", num(quiet(TraMineR::seqlogp(s34b, prob = "freq", begin = "freq", with.missing = FALSE))))

## 041: dissvar with three weights for four cases (R recycles them) and a 2 x 3 matrix
## (R computes a value).
d41 <- matrix(c(0, 1, 2, 3, 1, 0, 1, 2, 2, 1, 0, 1, 3, 2, 1, 0), 4)
add("dissvar_lenient_input", "short_weights", num(quiet(TraMineR::dissvar(d41, weights = c(1, 2, 3)))))
add("dissvar_lenient_input", "non_square", num(quiet(TraMineR::dissvar(matrix(0, 2, 3)))))

## 038: tmrWeightedInertiaDist on an asymmetric matrix (it adds w[j] w[i] D[j, i], the lower
## triangle, weightedinertia.cpp:28-29), times the total weight to undo its normalisation.
d38 <- matrix(c(0, 1, 2, 10, 0, 3, 20, 30, 0), 3, byrow = TRUE)
for (w in list(c(1, 1, 1), c(0.5, 2, 3))) {
  add(paste0("weighted_inertia_dist_", paste(w, collapse = "_")), "raw_sum",
      num(.Call(TraMineR:::C_tmrWeightedInertiaDist, d38, 3L, 0L, 1:3, w, 0L) * sum(w)))
}

## 031: disstree weights whose double sum differs from R's long-double sum.
g31 <- c(0, 0, 0, 1, 1, 1); d31 <- ifelse(outer(g31, g31, "=="), 1, 5); diag(d31) <- 0
w31 <- c(9.5e15, 1, 1, 499999999999998.0625, 1, 1)
t31 <- quiet(TraMineR::disstree(as.dist(d31) ~ x, data = data.frame(x = factor(c("a","a","a","b","b","b"))),
                                weights = w31, min.size = 0.05, max.depth = 2, R = 1, weight.permutation = "diss"))
add("disstree_long_double_weights", "root_n", num(t31$root$info$n))
add("disstree_long_double_weights", "root_is_leaf", num(as.integer(is.null(t31$root$split))))

## 008: disstree rules print a numeric break with 5 digits (disstree.R:63-70), so a break of
## 1/3 reads 0.33333 and the rules assign every case to one leaf.
x8 <- rep(c(1/3, 2/3), 6); n8 <- 12
d8 <- abs(outer(x8, x8, "-")) * 3 + 0.01 * (1 - diag(n8))
t8 <- quiet(TraMineR::disstree(d8 ~ x, data = data.frame(x = x8), R = 1, min.size = 0.1, max.depth = 2))
r8 <- TraMineR::disstree.get.rules(t8)
add("disstree_rules_break_digits", "breaks", num(t8$root$split$breaks))
add("disstree_rules_break_digits", "rules", txt(r8))
add("disstree_rules_break_digits", "assign", num(TraMineR::disstree.assign(r8, data.frame(x = x8))))
add("disstree_rules_break_digits", "leaves", num(TraMineR::disstreeleaf(t8)))

## TX-FIX-20261122-040: a numeric split with every observed value on the left and only the
## missing values on the right; the rules keep R's threshold "6".
p8b <- c(0, 0.1, 0.2, 0.3, 0.4, 0.5, 10, 10.1)
d8b <- as.matrix(dist(p8b))
t8b <- quiet(TraMineR::disstree(d8b ~ x, data = data.frame(x = c(1, 2, 3, 4, 5, 6, NA, NA)), R = 1,
                                min.size = 0.125))
add("disstree_rules_missing_side", "rules", txt(TraMineR::disstree.get.rules(t8b)))
add("disstree_rules_missing_side", "leaves", num(TraMineR::disstreeleaf(t8b)))

## 054: disstree with a date predictor (R factorises it; levels are as.character of the dates).
d54 <- as.matrix(dist(c(1, 1.2, 1.1, 5, 5.2, 5.1)))
when54 <- as.Date(c("2020-01-05", "2020-01-05", "2020-01-05", "2021-03-01", "2021-03-01", "2021-03-01"))
t54 <- quiet(TraMineR::disstree(d54 ~ when, data = data.frame(when = when54), R = 1, min.size = 0.1, max.depth = 2))
add("disstree_date_labels", "labels", txt(sort(unique(as.character(TraMineR::disstreeleaf(t54, label = TRUE))))))
add("disstree_date_labels", "rules", txt(TraMineR::disstree.get.rules(t54)))
ct54 <- as.POSIXct(c("2020-01-05 10:30:00", "2020-01-05 10:30:00", "2020-01-05 10:30:00",
                     "2021-03-01 08:00:00", "2021-03-01 08:00:00", "2021-03-01 08:00:00"), tz = "UTC")
t54b <- quiet(TraMineR::disstree(d54 ~ when, data = data.frame(when = ct54), R = 1, min.size = 0.1, max.depth = 2))
add("disstree_date_labels", "datetime_labels", txt(sort(unique(as.character(TraMineR::disstreeleaf(t54b, label = TRUE))))))

## 033: seqdomassoc with struct.zero = FALSE and a declared but unobserved state: loglin's
## Pearson statistic is NaN (0/0 cells of the empty margin), so R drops v and p(v).
a33 <- as.data.frame(rbind(strsplit("aabb", "")[[1]], strsplit("abab", "")[[1]], strsplit("bbaa", "")[[1]],
                           strsplit("aaab", "")[[1]], strsplit("baba", "")[[1]], strsplit("abba", "")[[1]]))
b33 <- as.data.frame(rbind(strsplit("xxyy", "")[[1]], strsplit("xyxy", "")[[1]], strsplit("yyxx", "")[[1]],
                           strsplit("xxxy", "")[[1]], strsplit("yxyx", "")[[1]], strsplit("xyyx", "")[[1]]))
s33a <- quiet(TraMineR::seqdef(a33, alphabet = c("a", "b", "c"))); s33b <- quiet(TraMineR::seqdef(b33, alphabet = c("x", "y")))
r33 <- quiet(TraMineR::seqdomassoc(list(s33a, s33b), struct.zero = FALSE, dnames = c("Dom1", "Dom2")))
add("seqdomassoc_empty_margin", "columns", txt(colnames(r33)))
add("seqdomassoc_empty_margin", "row", num(unlist(r33[1, ])))

## G7-02: dissassoc's group table and statistics with random weights, bit for bit (R sums in
## long double). Each case stores its matrix, weights and groups.
for (trial in 1:6) {
  set.seed(trial); n7 <- 20
  d7 <- as.matrix(dist(matrix(runif(n7 * 3), n7))); w7 <- runif(n7, 0.1, 3); g7 <- sample(c("a", "b", "c"), n7, TRUE)
  a7 <- quiet(TraMineR::dissassoc(d7, g7, weights = w7, R = 1, weight.permutation = "diss"))
  case7 <- paste0("dissassoc_long_double_", trial)
  add(case7, "diss", num(d7)); add(case7, "weights", num(w7)); add(case7, "group", txt(g7))
  add(case7, "groups_n", num(a7$groups$n)); add(case7, "groups_disc", num(a7$groups$discrepancy))
  add(case7, "stat", num(a7$stat$t0))
}

## 022: dissrf grp.meth = "prop" boundaries with weights whose double cumulative sum overshoots
## (R's sum and cumsum accumulate in long double, dissrf.R:42-47, 95).
x22 <- 1:9; d22 <- as.matrix(dist(x22))
w22 <- c(0.9, 0.5, 0.1, 0.7, 0.2, 0.8, 0.7, 0.3, 0.6)
rf22 <- quiet(TraMineR::dissrf(d22, k = 3, weights = w22, sortv = x22))
add("dissrf_prop_long_double", "start", num(rf22$wg[, "start"]))
add("dissrf_prop_long_double", "end", num(rf22$wg[, "end"]))
add("dissrf_prop_long_double", "medoids", num(rf22$medoids))

## 023: weighted dissrf's R2 divides a weighted residual by an unweighted total
## (dissrf.R:59, 164-167); both group medoids are the global medoid here.
x23 <- c(0, 1, 2, 10, 11, 12); d23 <- as.matrix(dist(x23))
rf23 <- quiet(TraMineR::dissrf(d23, k = 2, weights = c(1, 1, 1, 1, 1, 1000), sortv = 1:6))
add("dissrf_weighted_r2", "medoids", num(rf23$medoids))
add("dissrf_weighted_r2", "R2", num(rf23$R2))

## 006: seqemlt's weighted transition rates weight both factors of the cross product
## (seqemlt.R:51-82: disj.pond <- diag(poids) %*% disj; crossprod / sum(disj.pond)).
rows6 <- rbind(c("A","A","B"), c("A","B","B"), c("B","B","A"), c("A","A","A"), c("B","A","B"))
for (scale in c(1, 2)) {
  e6 <- TraMineRextras::seqemlt(quiet(TraMineR::seqdef(rows6, weights = scale * c(1, 2, 1, 3, 1))))
  add(paste0("seqemlt_weight_scale_", scale), "transrate_row1", num(e6$sit.transrate[1, ]))
}

## 067: seqdiff with a numeric group whose values agree to 15 digits (factor() merges them).
s67 <- quiet(TraMineR::seqdef(rbind(c("A","A","B","B"), c("A","B","B","B"), c("B","B","A","A"),
                                    c("A","A","A","B"), c("B","A","B","B"), c("A","B","A","B"))))
g67 <- c(1.0, 1.0000000000000002, 2.0, 2.0, 1.0, 2.0)
dd67 <- quiet(TraMineR::seqdiff(s67, group = g67, cmprange = c(0, 1), seqdist.args = list(method = "HAM")))
add("seqdiff_merged_levels", "columns", txt(colnames(dd67$discrepancy)))

## 069: seqMD with ch.sep = "%" (R checks alphabet(with.missing = TRUE): the states and nr,
## not void; seqMD.R:57).
a69 <- quiet(TraMineR::seqdef(rbind(c("A","A","B"), c("B","A","B"))))
b69 <- quiet(TraMineR::seqdef(rbind(c("x","y","y"), c("x","x","y"))))
md69 <- quiet(TraMineR::seqMD(list(a69, b69), ch.sep = "%"))
add("seqmd_void_separator", "alphabet", txt(TraMineR::alphabet(md69)))
add("seqmd_void_separator", "cells", txt(t(as.matrix(md69))))

## 021: event names containing "-": seqentrans counts transitions by splitting the label on
## "-" (seqentrans.R:7-10) and seqerules splits it too (seqerules.R).
e21 <- quiet(TraMineR::seqecreate(id = c(1, 1, 2, 2, 3, 3), timestamp = c(0, 1, 0, 1, 0, 2),
                                  event = c("full-time", "unemployed", "full-time", "unemployed", "full-time", "unemployed")))
f21 <- quiet(TraMineR::seqefsub(e21, min.support = 1))
t21 <- quiet(TraMineRextras::seqentrans(f21))
add("event_names_with_hyphen", "subseq", txt(as.character(f21$subseq)))
add("event_names_with_hyphen", "ntrans", num(t21$data$ntrans))
add("event_names_with_hyphen", "nevent", num(t21$data$nevent))
add("event_names_with_hyphen", "rules_error", refusal(quiet(TraMineR:::seqerules(f21))))

## G8-05: seqefsub(str.subseq = ...) parsing of user subsequences (seqecreate.R:144-164).
e805 <- quiet(TraMineR::seqecreate(id = c(1, 1, 2, 2), timestamp = c(0, 1, 0, 1), event = c("a", "b", "a", "b")))
for (k805 in seq_along(c("(a)", "(a,)", " (a)", "(a) ", "(a)-(b)", "(a) - ( b )"))) {
  s805 <- c("(a)", "(a,)", " (a)", "(a) ", "(a)-(b)", "(a) - ( b )")[k805]
  r805 <- tryCatch(paste(as.character(quiet(TraMineR::seqefsub(e805, str.subseq = s805))$subseq), collapse = " | "),
                   error = function(err) paste0("ERROR:", conditionMessage(err)))
  add(paste0("str_subseq_parse_", k805), "input", s805)
  add(paste0("str_subseq_parse_", k805), "result", r805)
}

## 030: wtd.fivenum.tmr with equal weights other than 1 uses sum(weights) as the number of
## observations (TraMineR-wtd-stats.R:141-143); fivenum is the equal-weights answer.
add("wtd_fivenum_equal_weights", "fivenum", num(stats::fivenum(c(0, 4))))
add("wtd_fivenum_equal_weights", "fivenum_odd", num(stats::fivenum(c(1, 5, 2))))
r30 <- tryCatch(paste(sprintf("%.17g", TraMineR:::wtd.fivenum.tmr(c(0, 4), c(2, 2))), collapse = " "),
                error = function(e) paste0("ERROR:", conditionMessage(e)))
add("wtd_fivenum_equal_weights", "r_weights_2", r30)

## 053: cells spelled like the nr marker, then HAM with with.missing = TRUE (R stops).
s53 <- quiet(TraMineR::seqdef(cbind(c("A", "*"), c("*", "B"))))
add("nr_spelled_cells_ham", "error", refusal(quiet(TraMineR::seqdist(s53, method = "HAM", with.missing = TRUE))))

## 017: factor() of one-kind grouping vectors (the controls of the bool/number refusal).
factor_cases <- list(logical = c(TRUE, FALSE, TRUE), numeric = c(1, 2, 1.0), logical_same = c(TRUE, TRUE))
for (case in names(factor_cases)) {
  f <- factor(factor_cases[[case]])
  add(paste0("factor_", case), "levels", txt(levels(f)))
  add(paste0("factor_", case), "codes", num(as.integer(f)))
}

writeLines(c("# what R does in the cases of the 2026-11-22 integrated audit's findings",
             "\"case\",\"key\",\"value\"", rows),
           file.path(out_dir, "integrated_audit_fixes.csv"))
