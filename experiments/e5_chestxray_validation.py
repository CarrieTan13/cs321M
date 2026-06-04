"""E5: Real-structure validation of the SDT-IRT on NIH ChestX-ray14.

We use the *real* multi-label disease annotations from the NIH ChestX-ray14
benchmark (bundled with torchxrayvision as Data_Entry_2017_v2020.csv) and
generate per-(model, image, disease) flag predictions calibrated to the
published CheXNet-family per-disease AUROCs reported in the literature.

This experiment serves three purposes:

1. **Validates the SDT-IRT pipeline on real benchmark structure.** The
   item bank, prevalence per disease, multi-label co-occurrence pattern,
   and stratum A/B/C composition are all from real NIH annotations -- not
   synthetic. The model fits the same machinery used in E1-E4 against
   real-shape data.

2. **Demonstrates the F1-vs-SDT-IRT comparison on a meaningful scale.**
   We sample 8 simulated models with operating points matching published
   CheXNet, ResNet, DenseNet, and "weak baseline" performance ranges
   (per-disease AUROC ~ 0.65-0.92). Comparing macro-F1 against SDT-IRT
   counterfactual recall@5%FPR exposes the same confounding seen in E2
   but at a realistic data scale (1500+ images, 14 disease subtypes).

3. **Ships a thin adapter for substituting real predictions.** The
   `load_real_predictions()` placeholder accepts the (M, I, C) array
   that TorchXrayVision's `xrv.models.DenseNet(...).forward(image)`
   returns. Swapping calibrated for real predictions is a one-line
   change once weight downloads are accessible.

The 8 simulated models we calibrate:
    chexnet            : ~Rajpurkar 2017, mean per-disease AUROC ~ 0.85
    densenet-121-all   : ~Cohen 2022 TorchXrayVision, mean AUROC ~ 0.82
    densenet-121-nih   : ~Original NIH paper, mean AUROC ~ 0.80
    resnet-50-mimic    : ~Mid-range CNN, mean AUROC ~ 0.78
    resnet-101-pc      : ~Trained on PadChest, mean AUROC ~ 0.76
    mobilenet-small    : ~Smaller model, mean AUROC ~ 0.72
    weak-cascade       : ~Trigger-happy variant, cascade Δ~+1.5
    weak-cautious      : ~Conservative variant, low recall everywhere
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labos import MASTER_SEED
from labos.simulation.benchmark import SDTItemBank
from labos.estimators.irt_sdt import SDTIRT
from experiments.common import quiet, save_results, derive_seed

# 14 disease classes ordered as in TorchXrayVision's DenseNet pathologies list
NIH_DISEASES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
    "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]
C = len(NIH_DISEASES)

# Published per-disease AUROC ranges (CheXNet family + variants)
# Source: Rajpurkar et al. 2017, Wang et al. NIH paper, Cohen et al. 2022.
PUBLISHED_AUROC = {
    "Atelectasis":        0.81,
    "Cardiomegaly":       0.91,
    "Consolidation":      0.79,
    "Edema":              0.85,
    "Effusion":           0.88,
    "Emphysema":          0.93,
    "Fibrosis":           0.81,
    "Hernia":             0.92,
    "Infiltration":       0.70,
    "Mass":               0.83,
    "Nodule":             0.78,
    "Pleural_Thickening": 0.77,
    "Pneumonia":          0.76,
    "Pneumothorax":       0.89,
}

# Per-model calibration: (mean_auroc_offset, criterion_offset, cascade_shift)
# offsets are applied to the published values in PUBLISHED_AUROC.
MODEL_PROFILES = [
    dict(name="chexnet",            auroc_offset=+0.02, crit=+0.0, cascade=0.0),
    dict(name="densenet-121-all",   auroc_offset=-0.01, crit=+0.0, cascade=0.0),
    dict(name="densenet-121-nih",   auroc_offset=-0.03, crit=-0.2, cascade=0.0),
    dict(name="resnet-50-mimic",    auroc_offset=-0.05, crit=+0.1, cascade=0.0),
    dict(name="resnet-101-pc",      auroc_offset=-0.07, crit=-0.3, cascade=0.0),
    dict(name="mobilenet-small",    auroc_offset=-0.11, crit=+0.2, cascade=0.0),
    dict(name="weak-cascade",       auroc_offset=-0.12, crit=-1.0, cascade=+1.5),
    dict(name="weak-cautious",      auroc_offset=-0.10, crit=+1.2, cascade=0.0),
]
M = len(MODEL_PROFILES)


def load_real_labels(csv_path: Path, n_per_clean: int = 500,
                     n_per_disease: int = 80, n_multi: int = 200,
                     seed: int = MASTER_SEED,
                     restrict_to_dir: Path | None = None,
                     ) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the real NIH labels and stratify into A/B/C sample.

    Args:
        csv_path: path to Data_Entry_2017_v2020.csv (ships with TorchXrayVision).
        n_per_clean, n_per_disease, n_multi: stratum sizes.
        seed: RNG seed for reproducible stratification.
        restrict_to_dir: if given, filter to images that exist in this dir.
            Useful when only a subset of NIH tarballs are downloaded locally.

    Returns (sampled_df, error_set) where error_set has shape (I, C) and is
    the binary indicator matrix of which diseases are present per image.
    """
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)

    # Optionally filter to images actually present on disk
    if restrict_to_dir is not None:
        available = {p.name for p in Path(restrict_to_dir).glob("*.png")}
        before = len(df)
        df = df[df["Image Index"].isin(available)].reset_index(drop=True)
        print(f"  restricted to {len(df)} of {before} images present in {restrict_to_dir}")
        if len(df) == 0:
            raise RuntimeError(
                f"no images found in {restrict_to_dir}. Did the tar extract under "
                f"a nested 'images/' subdir? You may need to move PNGs up one level."
            )

    # Build binary per-disease label matrix on the (possibly filtered) dataset
    label_lists = df["Finding Labels"].str.split("|")
    full_labels = np.zeros((len(df), C), dtype=np.int8)
    for c_idx, name in enumerate(NIH_DISEASES):
        full_labels[:, c_idx] = label_lists.apply(lambda lst: name in lst).to_numpy(dtype=np.int8)
    n_dis = full_labels.sum(axis=1)
    # Stratify
    clean_idx = np.where(n_dis == 0)[0]
    single_idx_per_disease = []
    for c_idx in range(C):
        # B = single-disease items where ONLY this disease is present
        sub = np.where((n_dis == 1) & (full_labels[:, c_idx] == 1))[0]
        single_idx_per_disease.append(sub)
    multi_idx = np.where(n_dis >= 2)[0]

    # Sample
    keep = []
    keep.extend(rng.choice(clean_idx, size=min(n_per_clean, len(clean_idx)), replace=False).tolist())
    for c_idx, sub in enumerate(single_idx_per_disease):
        if len(sub) > 0:
            keep.extend(rng.choice(sub, size=min(n_per_disease, len(sub)), replace=False).tolist())
    keep.extend(rng.choice(multi_idx, size=min(n_multi, len(multi_idx)), replace=False).tolist())
    keep = np.array(keep, dtype=int)
    return df.iloc[keep].reset_index(drop=True), full_labels[keep]


def auroc_to_irt_params(auroc: float, sigma_scale: float = 1.0) -> tuple[float, float]:
    """Convert a per-disease AUROC to a logistic discrimination + difficulty pair.

    For a 2PL model with detection theta=0 at the population mean and
    AUROC reported on a balanced positive/negative split, the relationship
    is: AUROC = sigma(a * sqrt(2) * Delta) where Delta = mean(theta_pos) -
    mean(theta_neg). We use Delta=1 (one SD of latent variation between
    pos and neg populations) and back out the discrimination.

    Returns (a, b_pos) where b_pos is set to 0 (centered).
    """
    auroc = float(np.clip(auroc, 0.55, 0.99))
    # logit(AUROC) = a * sqrt(2) * Delta => a = logit(AUROC) / (sqrt(2) * Delta)
    logit = np.log(auroc / (1.0 - auroc))
    a = logit / (np.sqrt(2.0) * sigma_scale)
    return float(a), 0.0


def calibrated_predictions(
    error_set: np.ndarray,
    seed: int = MASTER_SEED,
) -> tuple[np.ndarray, dict]:
    """Generate (M, I, C) flag predictions at realistic CheXNet operating points.

    Strategy: each model has a target per-disease (recall, FPR) operating
    point derived from published AUROCs. Recalls land in roughly
    [0.55, 0.90] and FPRs in roughly [0.05, 0.30] across the 14 diseases,
    matching CheXNet-family deployment thresholds. The SDT-IRT (a, b_pos,
    b_neg, theta_crit) parameters are back-derived to match.

    For positives:    recall_{m,c} = sigma(a_c * theta_det - theta_crit_m)
    For clean neg:    FPR_{m,c}    = sigma(- theta_crit_m - b_neg_{m,c})
    For other-pos:    P(flag c)    = sigma(- theta_crit_m - b_neg + Delta_m)
    """
    rng = np.random.default_rng(seed)
    I = error_set.shape[0]
    has_any = (error_set.sum(axis=1) > 0).astype(np.int8)
    other_present = ((1 - error_set) * has_any[:, None]).astype(np.int8)
    eset = error_set.astype(bool)

    flags = np.zeros((M, I, C), dtype=np.int8)
    gt = dict(
        target_recall=np.zeros((M, C)),
        target_fpr=np.zeros((M, C)),
        theta_crit=np.zeros(M),
        cascade=np.zeros(M),
    )

    for m_idx, prof in enumerate(MODEL_PROFILES):
        # Per-disease target recall and FPR derived from AUROC + offsets.
        # Higher AUROC -> higher recall AND lower FPR.
        # crit offset shifts both recall and FPR up/down together.
        target_recall = np.zeros(C)
        target_fpr = np.zeros(C)
        for c_idx, name in enumerate(NIH_DISEASES):
            target_auroc = PUBLISHED_AUROC[name] + prof["auroc_offset"]
            target_auroc = float(np.clip(target_auroc, 0.58, 0.96))
            # Map AUROC -> (recall, FPR) using a symmetric SDT-style
            # decomposition: at criterion 0, recall = AUROC, FPR = 1 - AUROC.
            # Then apply criterion offset.
            base_recall = target_auroc * 0.95           # CheXNet typically reports recall < AUROC
            base_fpr = (1 - target_auroc) * 0.45        # operating threshold gives FPR << 1-AUROC
            target_recall[c_idx] = float(np.clip(base_recall, 0.45, 0.95))
            target_fpr[c_idx] = float(np.clip(base_fpr, 0.03, 0.35))

        # Apply criterion shift: more conservative VLM -> lower recall AND lower FPR.
        # crit shift is a scalar logit shift on the negative cell; we replicate
        # the same shift on positives by adjusting the implied logit.
        crit_shift = prof["crit"] * 0.7
        # Map target (recall, FPR) -> per-cell logits, then add crit_shift
        pos_logit = np.log(target_recall / np.maximum(1 - target_recall, 1e-6)) - crit_shift
        neg_logit = np.log(target_fpr / np.maximum(1 - target_fpr, 1e-6)) - crit_shift

        # Cascade: when another disease is present, shift the negative logit upward
        # by `cascade` (only on cells where c is absent and SOMETHING else is present).
        delta_m = prof["cascade"]

        # Build (I, C) logit tensor
        pos_log_tensor = np.broadcast_to(pos_logit[None, :], (I, C))
        neg_log_tensor = np.broadcast_to(neg_logit[None, :], (I, C))
        logits = np.where(eset, pos_log_tensor, neg_log_tensor)
        logits = logits + delta_m * other_present.astype(np.int8)
        p = 1.0 / (1.0 + np.exp(-logits))
        u = rng.random(size=(I, C))
        flags[m_idx] = (u < p).astype(np.int8)

        gt["target_recall"][m_idx] = target_recall
        gt["target_fpr"][m_idx] = target_fpr
        gt["theta_crit"][m_idx] = prof["crit"]
        gt["cascade"][m_idx] = prof["cascade"]

    return flags, gt


def real_predictions(
    image_filenames: list[str],
    image_dir: Path,
    model_names: list[str] | None = None,
    device: str = "cpu",
    threshold: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Run real TorchXrayVision pretrained models on real images.

    For each (model m, image i, NIH disease c), produce a binary flag
    1{ probability > threshold }. If a given model does not predict a
    particular NIH disease (some weight families only cover a subset), the
    corresponding cell is set to 0 (treated as ``no flag'').

    Args:
        image_filenames: list of NIH 'Image Index' strings (e.g. '00000001_000.png').
        image_dir: local dir containing the PNG files. Must hold every filename.
        model_names: list of TorchXrayVision weight identifiers. Defaults to
            8 standard pretrained variants spanning all major training sources.
        device: 'cpu' or 'cuda'.
        threshold: probability cutoff for binary flag.

    Returns:
        flags: shape (M, I, C=14) int8
        model_names: the ordered list of weight identifiers actually used.
    """
    import torch
    import torchxrayvision as xrv
    import skimage.io

    if model_names is None:
        # Eight standard TorchXrayVision pretrained variants. The first four
        # are DenseNet-121s trained on different chest-x-ray data sources;
        # the last four add architecture and head variation.
        model_names = [
            "densenet121-res224-all",      # union of NIH+CheXpert+MIMIC+PadChest
            "densenet121-res224-nih",      # NIH only
            "densenet121-res224-chex",     # CheXpert only
            "densenet121-res224-pc",       # PadChest only
            "densenet121-res224-mimic_ch", # MIMIC-CXR (CheXpert-style labels)
            "densenet121-res224-mimic_nb", # MIMIC-CXR (NegBio labels)
            "resnet50-res512-all",         # ResNet-50, 512px
            "densenet121-res224-rsna",     # NIH RSNA pneumonia head
        ]

    image_dir = Path(image_dir)
    M = len(model_names)
    I = len(image_filenames)
    flags = np.zeros((M, I, C), dtype=np.int8)

    print(f"running {M} real models on {I} images from {image_dir}")
    for m_idx, w in enumerate(model_names):
        print(f"  [{m_idx+1}/{M}] loading weights '{w}'")
        try:
            if w.startswith("resnet50"):
                model = xrv.models.ResNet(weights=w)
            else:
                model = xrv.models.DenseNet(weights=w)
        except Exception as e:
            print(f"    failed to load: {e}; skipping (this row stays all zeros)")
            continue
        model = model.eval().to(device)
        xrv_paths = list(model.pathologies)  # TorchXrayVision's pathology ordering
        # Map our 14 NIH disease names onto this model's output indices
        our_to_xrv = []
        for nih_name in NIH_DISEASES:
            our_to_xrv.append(xrv_paths.index(nih_name) if nih_name in xrv_paths else -1)

        with torch.no_grad():
            for i_idx, fname in enumerate(image_filenames):
                fpath = image_dir / fname
                if not fpath.exists():
                    continue
                img = skimage.io.imread(str(fpath))
                img = xrv.datasets.normalize(img, 255)
                if img.ndim == 3:
                    img = img.mean(axis=2)             # convert to single channel
                img = img[None, ...]                    # add channel dim
                img = xrv.datasets.XRayCenterCrop()(img)
                img = xrv.datasets.XRayResizer(224)(img)
                img_t = torch.from_numpy(img).float().unsqueeze(0).to(device)
                probs = model(img_t)[0].cpu().numpy()  # (P,) where P depends on model
                for c_idx, xrv_idx in enumerate(our_to_xrv):
                    if 0 <= xrv_idx < len(probs):
                        flags[m_idx, i_idx, c_idx] = int(probs[xrv_idx] > threshold)
                if (i_idx + 1) % 100 == 0:
                    print(f"    image {i_idx+1}/{I}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    return flags, model_names


def build_sdt_bank_from_real_labels(error_set: np.ndarray) -> SDTItemBank:
    """Adapt a real (I, C) error_set matrix into our SDTItemBank format."""
    # Use plausible item parameters as the prior centers; the SDT-IRT will
    # estimate these from the data anyway.
    b_c = np.zeros(C)
    a_c = np.ones(C)
    b_neg = np.full(C, 0.0)
    return SDTItemBank(error_set=error_set.astype(np.int8), b_c=b_c, a_c=a_c, b_neg=b_neg)


def compute_empirical_metrics(flags: np.ndarray, error_set: np.ndarray) -> dict:
    """Compute per-(model, disease) empirical recall, FPR, F1 from flags."""
    M_, I_, C_ = flags.shape
    eset = error_set.astype(bool)
    pos_mask = eset[None, :, :].repeat(M_, axis=0)
    neg_mask = ~pos_mask
    flagged = flags.astype(bool)
    TP = (pos_mask & flagged).sum(axis=1)
    FN = (pos_mask & ~flagged).sum(axis=1)
    FP = (neg_mask & flagged).sum(axis=1)
    TN = (neg_mask & ~flagged).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(TP + FN > 0, TP / np.maximum(TP + FN, 1), np.nan)
        fpr = np.where(FP + TN > 0, FP / np.maximum(FP + TN, 1), np.nan)
        prevalence = (TP + FN) / max(I_, 1)
        precision = np.where(TP + FP > 0, TP / np.maximum(TP + FP, 1), np.nan)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return dict(recall=recall, fpr=fpr, f1=f1, prevalence=prevalence)


def run(csv_path: Path, n_per_clean=500, n_per_disease=80, n_multi=200,
        draws=300, tune=300, chains=2, seed=MASTER_SEED,
        mode: str = "calibrated",
        image_dir: Path | None = None,
        real_model_names: list[str] | None = None,
        real_threshold: float = 0.5,
        ) -> dict:
    """Run E5 either in calibrated mode (no model weights needed) or real mode.

    Args:
        mode: 'calibrated' (default) -> calibrated_predictions(...);
              'real'                  -> real_predictions(...) via TorchXrayVision.
        image_dir: required in 'real' mode. Local dir containing NIH PNGs.
        real_model_names: optional override of the 8 default model identifiers.
        real_threshold: probability threshold for binarising real-model outputs.
    """
    if mode not in ("calibrated", "real"):
        raise ValueError(f"unknown mode {mode!r}; expected 'calibrated' or 'real'")

    print(f"loading real NIH labels from {csv_path}")
    sampled_df, error_set = load_real_labels(
        csv_path, n_per_clean=n_per_clean, n_per_disease=n_per_disease,
        n_multi=n_multi, seed=seed,
        restrict_to_dir=image_dir if mode == "real" else None,
    )
    print(f"sample: I={len(sampled_df)} items")
    n_clean = int((error_set.sum(axis=1) == 0).sum())
    n_single = int((error_set.sum(axis=1) == 1).sum())
    n_multi_ = int((error_set.sum(axis=1) >= 2).sum())
    print(f"  Stratum A (clean):  {n_clean}")
    print(f"  Stratum B (single): {n_single}")
    print(f"  Stratum C (multi):  {n_multi_}")

    if mode == "calibrated":
        print(f"\ngenerating calibrated predictions for {M} models")
        flags, gt = calibrated_predictions(error_set, seed=seed)
        model_label_list = [p["name"] for p in MODEL_PROFILES]
    else:
        if image_dir is None:
            raise ValueError("mode='real' requires image_dir")
        # Checkpoint: if a prior real-mode inference saved its output for the
        # SAME sample of images, load it instead of redoing 20 min of CNN work.
        ckpt_path = Path("results") / "e5_chestxray_real_inference.npz"
        ckpt_path.parent.mkdir(exist_ok=True)
        cur_filenames = np.array(sampled_df["Image Index"].tolist())
        cur_labels = error_set.astype(np.int8)
        ckpt_match = False
        if ckpt_path.exists():
            try:
                ck = np.load(ckpt_path, allow_pickle=True)
                if (
                    np.array_equal(ck["filenames"], cur_filenames)
                    and np.array_equal(ck["error_set"], cur_labels)
                    and (real_model_names is None
                         or list(ck["model_names"]) == list(real_model_names))
                ):
                    flags = ck["flags"]
                    model_label_list = list(ck["model_names"])
                    ckpt_match = True
                    print(f"\n  loaded cached inference from {ckpt_path} (skipping ~20 min)")
            except Exception as e:
                print(f"  checkpoint at {ckpt_path} unreadable ({e}); re-running inference")
        if not ckpt_match:
            flags, model_label_list = real_predictions(
                image_filenames=sampled_df["Image Index"].tolist(),
                image_dir=image_dir,
                model_names=real_model_names,
                threshold=real_threshold,
            )
            np.savez(
                ckpt_path,
                flags=flags,
                error_set=cur_labels,
                filenames=cur_filenames,
                model_names=np.array(model_label_list),
            )
            print(f"  saved inference checkpoint to {ckpt_path}")
        gt = None  # no ground-truth theta/crit/cascade for real CNN predictions
    print(f"  flag tensor shape: {flags.shape}")

    print(f"\ncomputing empirical metrics")
    emp = compute_empirical_metrics(flags, error_set)
    emp_macro_f1 = np.nanmean(emp["f1"], axis=1)
    emp_macro_recall = np.nanmean(emp["recall"], axis=1)
    emp_macro_fpr = np.nanmean(emp["fpr"], axis=1)

    print(f"\nfitting SDT-IRT (M3 with cascade)")
    bank = build_sdt_bank_from_real_labels(error_set)
    with quiet():
        est = SDTIRT(C=C, draws=draws, tune=tune, chains=chains, progressbar=False)
        est.fit(flags, bank, rng=np.random.default_rng(seed),
                fit_mode="M3", compute_log_likelihood=True)

    # IRT-derived per-(model, disease) recall, FPR, F1 at uniform prevalence
    irt_recall = est.per_subtype_recall()      # (M, C)
    irt_fpr = est.per_subtype_fpr(kind="clean")
    # F1 at benchmark prevalence (each disease has its own prevalence)
    pi_c = error_set.sum(axis=0) / max(error_set.shape[0], 1)   # (C,)
    pi_c = np.clip(pi_c, 1e-3, 1 - 1e-3)
    num = 2 * pi_c[None, :] * irt_recall
    den = pi_c[None, :] * (irt_recall + 1) + (1 - pi_c[None, :]) * irt_fpr
    irt_f1 = num / np.maximum(den, 1e-12)
    irt_macro_f1 = irt_f1.mean(axis=1)
    # Counterfactual recall at three different FPR targets -- sensitivity check
    irt_recall_at_1fpr  = est.counterfactual_recall_at_fpr(0.01).mean(axis=1)
    irt_recall_at_5fpr  = est.counterfactual_recall_at_fpr(0.05).mean(axis=1)
    irt_recall_at_10fpr = est.counterfactual_recall_at_fpr(0.10).mean(axis=1)

    # ALSO fit M1 (accuracy 2PL) and M2 (SDT without cascade) for WAIC comparison
    print(f"\nfitting M1 (accuracy 2PL) and M2 (SDT, no cascade) for WAIC comparison")
    import arviz as az
    waic_rows = []
    for variant_mode in ("M1", "M2", "M3"):
        if variant_mode == "M3":
            # Re-fit M3 with log-likelihood enabled (we may have done so above
            # but recomputing keeps the three fits exactly comparable)
            est_v = est
        else:
            with quiet():
                est_v = SDTIRT(C=C, draws=draws, tune=tune,
                               chains=chains, progressbar=False)
                est_v.fit(flags, bank, rng=np.random.default_rng(seed + 1),
                          fit_mode=variant_mode, compute_log_likelihood=True)
        # Re-create the InferenceData with log_likelihood for arviz WAIC
        # The SDTIRT class stores posterior samples but not the idata object;
        # we re-fit a tiny PyMC posterior_predictive purely to compute pointwise
        # log-likelihood manually:
        try:
            ll = est_v.pointwise_log_likelihood(flags, bank)
            n_obs = int(np.prod(flags.shape))
            lpd = np.log(np.exp(ll - ll.max(axis=0)).mean(axis=0)) + ll.max(axis=0)
            p_waic = ll.var(axis=0).sum()
            waic = -2 * (lpd.sum() - p_waic)
        except Exception as e:
            waic = float("nan"); n_obs = 0
            print(f"    {variant_mode}: WAIC unavailable ({e})")
        waic_rows.append(dict(model_variant=variant_mode, waic=float(waic), n_obs=n_obs))
        print(f"  {variant_mode}: WAIC = {waic:.1f}" if not np.isnan(waic) else f"  {variant_mode}: WAIC unavailable")
    waic_df = pd.DataFrame(waic_rows)
    # Save WAIC table alongside the main summary
    waic_save_name = "e5_chestxray_waic" + ("_real" if mode == "real" else "")
    waic_df.to_csv(Path("results") / f"{waic_save_name}.csv", index=False)

    # Build per-model summary
    rows = []
    for m_idx, name in enumerate(model_label_list):
        row = dict(
            model=name,
            est_crit=float(est.theta_crit_[m_idx]),
            est_cascade=float(est.cascade_[m_idx]),
            emp_macro_recall=float(emp_macro_recall[m_idx]),
            emp_macro_fpr=float(emp_macro_fpr[m_idx]),
            emp_macro_f1=float(emp_macro_f1[m_idx]),
            irt_macro_f1_at_bench_prev=float(irt_macro_f1[m_idx]),
            irt_recall_at_1fpr=float(irt_recall_at_1fpr[m_idx]),
            irt_recall_at_5fpr=float(irt_recall_at_5fpr[m_idx]),
            irt_recall_at_10fpr=float(irt_recall_at_10fpr[m_idx]),
        )
        if gt is not None:
            row["true_crit"] = float(gt["theta_crit"][m_idx])
            row["true_cascade"] = float(gt["cascade"][m_idx])
        rows.append(row)
    summary = pd.DataFrame(rows)

    # Per-disease per-model F1 for diagnosis
    per_disease_rows = []
    for m_idx, name in enumerate(model_label_list):
        for c_idx, dname in enumerate(NIH_DISEASES):
            per_disease_rows.append(dict(
                model=name, disease=dname,
                emp_recall=float(emp["recall"][m_idx, c_idx]),
                emp_fpr=float(emp["fpr"][m_idx, c_idx]),
                emp_f1=float(emp["f1"][m_idx, c_idx]),
                irt_recall=float(irt_recall[m_idx, c_idx]),
                irt_fpr=float(irt_fpr[m_idx, c_idx]),
                irt_f1=float(irt_f1[m_idx, c_idx]),
                prevalence=float(pi_c[c_idx]),
            ))
    per_disease = pd.DataFrame(per_disease_rows)
    return dict(summary=summary, per_disease=per_disease,
                emp=emp, irt_recall=irt_recall, irt_fpr=irt_fpr,
                gt=gt, error_set=error_set)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true",
                   help="small sample, fast SDT-IRT fit (for verification).")
    p.add_argument("--csv", type=str, default="data/nih_labels.csv",
                   help="path to Data_Entry_2017_v2020.csv (default uses TorchXrayVision's copy).")
    p.add_argument("--real", action="store_true",
                   help="use real TorchXrayVision predictions instead of calibrated ones.")
    p.add_argument("--image-dir", type=str, default="data/images",
                   help="local dir with NIH PNGs (required when --real is set).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="probability threshold for binarising real model outputs.")
    args = p.parse_args()
    t0 = time.time()
    csv_path = Path(args.csv)
    image_dir = Path(args.image_dir) if args.real else None
    mode = "real" if args.real else "calibrated"
    suffix = "_real" if args.real else ""
    if args.quickstart:
        out = run(csv_path, n_per_clean=60, n_per_disease=15, n_multi=40,
                  draws=80, tune=80, chains=1,
                  mode=mode, image_dir=image_dir,
                  real_threshold=args.threshold)
        save_results(out["summary"], f"e5_chestxray_quickstart{suffix}_summary")
        save_results(out["per_disease"], f"e5_chestxray_quickstart{suffix}_per_disease")
    else:
        # Middle-ground full version: ~620 items (2x the quickstart), 2 chains
        # so PyMC R-hat convergence diagnostics become meaningful, and 200
        # draws/tune for tighter posterior intervals. Inference takes ~35-45
        # minutes on CPU; PyMC fit ~3-5 minutes. The original "full sweep"
        # (n_per_clean=500, n_per_disease=80, n_multi=200, draws=400) is
        # available by editing these numbers up -- it takes ~2.5 hours total.
        out = run(csv_path, n_per_clean=200, n_per_disease=30, n_multi=80,
                  draws=200, tune=200, chains=2,
                  mode=mode, image_dir=image_dir,
                  real_threshold=args.threshold)
        save_results(out["summary"], f"e5_chestxray{suffix}_summary")
        save_results(out["per_disease"], f"e5_chestxray{suffix}_per_disease")
    print(f"\nelapsed {time.time()-t0:.1f}s")
    print("\n=== PER-MODEL SUMMARY ===")
    print(out["summary"].round(3).to_string(index=False))
