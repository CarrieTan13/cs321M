"""Synthetic generators for the error-detection benchmark.

The benchmark answers three operational questions about a VLM error detector:
    Q1: does it know whether a procedure failed at all?
    Q2: when it flags, does it name the correct error type?
    Q3: for each error subtype, can it detect that subtype in a video?

A single item in the benchmark is described by its `error_set` -- the set of
true error subtypes present in the video. The VLM emits one binary flag
*per subtype* per item (so the per-item response is a length-C bit vector).

Items split into three strata:
    A (clean):        error_set = empty set
    B (single):       |error_set| = 1
    C (multi):        |error_set| >= 2

The data-generating process is a signal-detection-theory IRT (SDT-IRT)
with hierarchical detection ability + scalar criterion + per-subtype
negative intercept + per-VLM cascade-hallucination shift:

    P(flag c | c in Y)
        = sigma( a_c (theta_det[m, c] - b_c) - theta_crit[m] )
    P(flag c | c not in Y, Y = empty)
        = sigma( - theta_crit[m] - b_neg[c] )
    P(flag c | c not in Y, Y != empty)
        = sigma( - theta_crit[m] - b_neg[c] + Delta_m )

with conditional independence across subtypes given the latent parameters.

The classic per-item 2PL accuracy DGP (no criterion, no cascade) is also
exposed for backwards-compatibility experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from labos import NUM_CATEGORIES


# ---------------------------------------------------------------------------
# Legacy per-item 2PL bank (kept for benchmark-IRT-baseline comparison)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkItemBank:
    """A bank of single-class items scored by per-item correctness.

    Each item i has one subtype c(i), a difficulty b_i, and a discrimination
    a_i. The DGP is `P(correct) = sigma(a_i (theta[m, c(i)] - b_i))`. Used
    only for the legacy multidim 2PL IRT baseline.
    """

    subtype: np.ndarray       # shape (I,), int in [0, C)
    difficulty: np.ndarray    # shape (I,)
    discrimination: np.ndarray  # shape (I,)

    @property
    def I(self) -> int:
        return int(self.subtype.shape[0])


def sample_item_bank(
    I: int,
    rng: np.random.Generator,
    C: int = NUM_CATEGORIES,
    difficulty_sd: float = 1.0,
    discrimination_log_sd: float = 0.3,
    discrimination_log_mean: float = 0.0,
    subtype_probs: np.ndarray | None = None,
) -> BenchmarkItemBank:
    if I < 1:
        raise ValueError(f"I must be >= 1, got {I}")
    if subtype_probs is None:
        subtype_probs = np.full(C, 1.0 / C)
    subtype = rng.choice(C, size=I, p=subtype_probs).astype(np.int16)
    difficulty = rng.normal(0.0, difficulty_sd, size=I).astype(np.float64)
    log_a = rng.normal(discrimination_log_mean, discrimination_log_sd, size=I)
    discrimination = np.exp(log_a).astype(np.float64)
    return BenchmarkItemBank(
        subtype=subtype, difficulty=difficulty, discrimination=discrimination,
    )


def sample_benchmark_responses(
    theta_matrix: np.ndarray,
    item_bank: BenchmarkItemBank,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample (M, I) correctness matrix under multidim 2PL IRT (legacy DGP)."""
    M, C = theta_matrix.shape
    I = item_bank.I
    theta_at_item = theta_matrix[:, item_bank.subtype]
    logits = item_bank.discrimination[None, :] * (theta_at_item - item_bank.difficulty[None, :])
    p_correct = 1.0 / (1.0 + np.exp(-logits))
    u = rng.random(size=(M, I))
    return (u < p_correct).astype(np.int8)


# ---------------------------------------------------------------------------
# v2: SDT-IRT generative process with multi-label items and cascade.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SDTItemBank:
    """Error-detection benchmark with A/B/C strata and multi-label items.

    Each item i has a binary error membership matrix `error_set[i, c]`
    indicating whether subtype c is present in item i (1) or not (0).
    A-stratum items have error_set rows of zeros; B-stratum rows have
    exactly one 1; C-stratum rows have two or more 1s.

    Item parameters per subtype c:
        b_c[c]     -- positive-item difficulty (logit shift for positives)
        a_c[c]     -- positive-item discrimination (> 0)
        b_neg[c]   -- negative-item intercept for false-flagging subtype c
                      when c is absent and no other error is present

    The cascade-shift Delta_m is a per-VLM parameter (lives in the response
    generator, not the bank) -- it controls how much more (or less) the VLM
    is to false-flag a subtype on items where some other error is present.
    """

    error_set: np.ndarray  # shape (I, C), int8 in {0, 1}
    b_c: np.ndarray        # shape (C,)
    a_c: np.ndarray        # shape (C,), > 0
    b_neg: np.ndarray      # shape (C,)

    @property
    def I(self) -> int:
        return int(self.error_set.shape[0])

    @property
    def C(self) -> int:
        return int(self.error_set.shape[1])

    @property
    def stratum(self) -> np.ndarray:
        """0 for A (clean), 1 for B (single-error), 2 for C (multi-error)."""
        n = self.error_set.sum(axis=1)
        out = np.where(n == 0, 0, np.where(n == 1, 1, 2)).astype(np.int8)
        return out

    @property
    def n_clean(self) -> int:
        return int((self.error_set.sum(axis=1) == 0).sum())

    @property
    def n_single(self) -> int:
        return int((self.error_set.sum(axis=1) == 1).sum())

    @property
    def n_multi(self) -> int:
        return int((self.error_set.sum(axis=1) >= 2).sum())


def sample_sdt_item_bank(
    n_clean: int,
    n_single_per_subtype: int,
    n_multi: int,
    rng: np.random.Generator,
    C: int = NUM_CATEGORIES,
    multi_errors_per_item: tuple[int, ...] = (2, 3),
    b_c_sd: float = 0.5,
    a_log_mean: float = 0.0,
    a_log_sd: float = 0.2,
    b_neg_mean: float = 0.0,
    b_neg_sd: float = 0.3,
) -> SDTItemBank:
    """Sample an A/B/C-stratified benchmark.

    Args:
        n_clean: number of A-stratum items (no errors).
        n_single_per_subtype: number of B-stratum items per error subtype.
        n_multi: total number of C-stratum items.
        rng: numpy random generator.
        C: number of error subtypes.
        multi_errors_per_item: how many distinct subtypes each C item carries.
            Sampled uniformly from this tuple for each C item.
        b_c_sd, a_log_mean, a_log_sd: per-subtype positive item params.
        b_neg_mean, b_neg_sd: per-subtype negative intercept; larger b_neg
            -> easier to false-flag (higher baseline FPR).

    Item ordering: A items first, then B items grouped by subtype, then C items.
    """
    if n_clean < 0 or n_single_per_subtype < 0 or n_multi < 0:
        raise ValueError("strata sizes must be non-negative")
    if any(m < 2 or m > C for m in multi_errors_per_item):
        raise ValueError(f"multi_errors_per_item entries must be in [2, {C}]")

    items: list[np.ndarray] = []
    # A: clean
    items.append(np.zeros((n_clean, C), dtype=np.int8))
    # B: single-error, one block per subtype
    for c in range(C):
        block = np.zeros((n_single_per_subtype, C), dtype=np.int8)
        block[:, c] = 1
        items.append(block)
    # C: multi-error
    multi_block = np.zeros((n_multi, C), dtype=np.int8)
    for i in range(n_multi):
        k = int(rng.choice(multi_errors_per_item))
        chosen = rng.choice(C, size=k, replace=False)
        multi_block[i, chosen] = 1
    items.append(multi_block)

    error_set = np.concatenate(items, axis=0)
    b_c = rng.normal(0.0, b_c_sd, size=C).astype(np.float64)
    a_c = np.exp(rng.normal(a_log_mean, a_log_sd, size=C)).astype(np.float64)
    b_neg = rng.normal(b_neg_mean, b_neg_sd, size=C).astype(np.float64)
    return SDTItemBank(error_set=error_set, b_c=b_c, a_c=a_c, b_neg=b_neg)


def sample_sdt_benchmark_responses(
    theta_det_matrix: np.ndarray,
    theta_crit: np.ndarray,
    cascade_shift: np.ndarray,
    item_bank: SDTItemBank,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample per-subtype VLM flags under the v2 four-cell SDT-IRT likelihood.

    Returns:
        flags: shape (M, I, C) int8 in {0, 1}. flags[m, i, c] = 1 means
            VLM m flagged subtype c on item i.
    """
    M, C = theta_det_matrix.shape
    if theta_crit.shape != (M,):
        raise ValueError(f"theta_crit must have shape ({M},)")
    if cascade_shift.shape != (M,):
        raise ValueError(f"cascade_shift must have shape ({M},)")
    if item_bank.C != C:
        raise ValueError("item_bank.C must match theta_det_matrix C")
    I = item_bank.I

    # Per-item indicator: does the item have at least one error somewhere?
    item_has_any = (item_bank.error_set.sum(axis=1) > 0).astype(np.int8)
    # Broadcastable shapes: M, I, C
    eset = item_bank.error_set[None, :, :]                # (1, I, C)
    other_present = (item_has_any[None, :, None]
                     * (1 - eset)).astype(np.int8)        # (1, I, C); 1 only when other-error
    # Positive logits (cell 1): c present
    pos_logits = (
        item_bank.a_c[None, None, :]
        * (theta_det_matrix[:, None, :] - item_bank.b_c[None, None, :])
        - theta_crit[:, None, None]
    )                                                     # (M, 1, C) broadcast vs (1, I, C)
    pos_logits = pos_logits + 0.0 * eset                  # ensure shape (M, I, C)
    # Negative logits cell 3 (clean): -theta_crit - b_neg_c
    neg_clean_logits = (
        -theta_crit[:, None, None]
        - item_bank.b_neg[None, None, :]
        + 0.0 * eset
    )
    # Negative logits cell 4 (other-error present): + cascade_shift
    neg_other_logits = neg_clean_logits + cascade_shift[:, None, None]
    # Compose
    logits = np.where(
        eset.astype(bool),
        pos_logits,
        np.where(other_present.astype(bool), neg_other_logits, neg_clean_logits),
    )
    p_flag = 1.0 / (1.0 + np.exp(-logits))
    u = rng.random(size=(M, I, C))
    return (u < p_flag).astype(np.int8)


# ---------------------------------------------------------------------------
# Empirical metrics for the v2 benchmark
# ---------------------------------------------------------------------------


def confusion_counts(
    flags: np.ndarray,
    item_bank: SDTItemBank,
) -> dict[str, np.ndarray]:
    """Compute per-(VLM, subtype) confusion-matrix counts.

    Args:
        flags: shape (M, I, C), VLM flag decisions per (model, item, subtype).
        item_bank: SDTItemBank with `error_set` shape (I, C).

    Returns dict with arrays of shape (M, C):
        TP_c, FN_c, FP_c, TN_c
        recall_c   = TP_c / (TP_c + FN_c)
        fpr_c      = FP_c / (FP_c + TN_c)           per-subtype FPR
        fpr_c_clean= FP from clean items only
        fpr_c_other= FP from other-error items
    """
    M, I, C = flags.shape
    if item_bank.error_set.shape != (I, C):
        raise ValueError("item_bank.error_set must have shape (I, C)")
    eset = item_bank.error_set.astype(bool)
    item_has_any = eset.any(axis=1)
    pos_mask = eset[None, :, :].repeat(M, axis=0)      # (M, I, C)
    neg_mask = ~pos_mask
    flagged = flags.astype(bool)

    TP_c = (pos_mask & flagged).sum(axis=1)
    FN_c = (pos_mask & ~flagged).sum(axis=1)
    FP_c = (neg_mask & flagged).sum(axis=1)
    TN_c = (neg_mask & ~flagged).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        recall_c = np.where(TP_c + FN_c > 0, TP_c / np.maximum(TP_c + FN_c, 1), np.nan)
        fpr_c = np.where(FP_c + TN_c > 0, FP_c / np.maximum(FP_c + TN_c, 1), np.nan)

    # FPR decomposition: clean vs other-error item negatives
    clean_neg = neg_mask & (~item_has_any[None, :, None])  # (M, I, C)
    other_neg = neg_mask & (item_has_any[None, :, None])
    FP_clean = (clean_neg & flagged).sum(axis=1)
    TN_clean = (clean_neg & ~flagged).sum(axis=1)
    FP_other = (other_neg & flagged).sum(axis=1)
    TN_other = (other_neg & ~flagged).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fpr_c_clean = np.where(FP_clean + TN_clean > 0, FP_clean / np.maximum(FP_clean + TN_clean, 1), np.nan)
        fpr_c_other = np.where(FP_other + TN_other > 0, FP_other / np.maximum(FP_other + TN_other, 1), np.nan)

    return dict(
        TP_c=TP_c, FN_c=FN_c, FP_c=FP_c, TN_c=TN_c,
        recall_c=recall_c, fpr_c=fpr_c,
        fpr_c_clean=fpr_c_clean, fpr_c_other=fpr_c_other,
        FP_clean=FP_clean, TN_clean=TN_clean,
        FP_other=FP_other, TN_other=TN_other,
    )


def f1_per_subtype(
    flags: np.ndarray,
    item_bank: SDTItemBank,
    prevalence_c: np.ndarray | None = None,
) -> np.ndarray:
    """Per-subtype F1 derived from `recall_c` and `fpr_c` at chosen prevalence.

    F1_c(pi) = 2 pi_c recall_c / (pi_c (recall_c + 1) + (1 - pi_c) fpr_c).

    `prevalence_c` defaults to the *benchmark's empirical* per-subtype prevalence.
    """
    cc = confusion_counts(flags, item_bank)
    M, C = cc["recall_c"].shape
    if prevalence_c is None:
        n_pos_c = item_bank.error_set.sum(axis=0)
        I = item_bank.I
        prevalence_c = n_pos_c / max(I, 1)
    pi = prevalence_c[None, :]
    R = cc["recall_c"]
    F = cc["fpr_c"]
    with np.errstate(divide="ignore", invalid="ignore"):
        num = 2.0 * pi * R
        den = pi * (R + 1.0) + (1.0 - pi) * F
        f1 = np.where(den > 0, num / den, np.nan)
    return f1


def macro_f1(
    flags: np.ndarray,
    item_bank: SDTItemBank,
    prevalence_c: np.ndarray | None = None,
) -> np.ndarray:
    """Macro-F1: simple mean over subtypes of per-subtype F1."""
    return np.nanmean(f1_per_subtype(flags, item_bank, prevalence_c), axis=1)


def total_error_metrics(
    flags: np.ndarray,
    item_bank: SDTItemBank,
    prevalence_any: float | None = None,
) -> dict[str, np.ndarray]:
    """Q1 metrics: "is *any* error present?" treating B union C as positive.

    Aggregates the per-subtype flag matrix into a per-item "any flag" decision
    (OR across subtypes), then computes binary recall, FPR, F1 against the
    ground-truth "any error" indicator.

    Args:
        flags: (M, I, C).
        item_bank: SDTItemBank.
        prevalence_any: deployment prevalence; defaults to empirical.

    Returns dict of shape-(M,) arrays:
        recall_any, fpr_any, f1_any.
    """
    M, I, C = flags.shape
    item_has_any = (item_bank.error_set.sum(axis=1) > 0).astype(bool)
    vlm_says_any = (flags.sum(axis=2) > 0).astype(bool)
    pos = item_has_any[None, :].repeat(M, axis=0)
    tp = (pos & vlm_says_any).sum(axis=1)
    fn = (pos & ~vlm_says_any).sum(axis=1)
    fp = (~pos & vlm_says_any).sum(axis=1)
    tn = (~pos & ~vlm_says_any).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_any = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
        fpr_any = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
    if prevalence_any is None:
        prevalence_any = float(item_has_any.mean())
    pi = prevalence_any
    num = 2.0 * pi * recall_any
    den = pi * (recall_any + 1.0) + (1.0 - pi) * fpr_any
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_any = np.where(den > 0, num / den, np.nan)
    return dict(recall_any=recall_any, fpr_any=fpr_any, f1_any=f1_any)


def type_identification_table(
    flags: np.ndarray,
    item_bank: SDTItemBank,
) -> np.ndarray:
    """Q2: per-VLM multi-label confusion matrix for error-type identification.

    For each (true subtype c, predicted subtype c') we count co-occurrences:
    on items containing true subtype c, how often does the VLM flag c'?
    This is restricted to items with at least one true error (B union C).

    Returns array of shape (M, C, C) where entry [m, c, c'] is the count of
    (true c, predicted c') co-occurrences for VLM m.

    Off-diagonal entries are confusions; diagonal is correct identification.
    """
    M, I, C = flags.shape
    eset = item_bank.error_set.astype(bool)
    any_mask = eset.any(axis=1)
    table = np.zeros((M, C, C), dtype=np.int64)
    if not any_mask.any():
        return table
    eset_sub = eset[any_mask]                       # (I_pos, C)
    flags_sub = flags[:, any_mask, :].astype(bool)  # (M, I_pos, C)
    # For each (true c, pred c'), count items where eset[c] AND flag[c'].
    # Use Einstein summation across the I_pos axis.
    table = np.einsum(
        "ic,mid->mcd",
        eset_sub.astype(np.int64),
        flags_sub.astype(np.int64),
    )
    return table


__all__ = [
    # legacy 2PL
    "BenchmarkItemBank", "sample_item_bank", "sample_benchmark_responses",
    # v2 SDT-IRT
    "SDTItemBank", "sample_sdt_item_bank", "sample_sdt_benchmark_responses",
    "confusion_counts", "f1_per_subtype", "macro_f1",
    "total_error_metrics", "type_identification_table",
]
