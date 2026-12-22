#!/usr/bin/env python3
"""Shared evaluation, linear-baseline, cluster-bootstrap, and diagnostic utilities (Items 10-16, 22-29, 34)."""

from __future__ import annotations

from collections import Counter
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid):
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "spearman": float("nan")}
    yt = yt[valid]
    yp = yp[valid]
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 0 else float("nan")
    rho = spearmanr(yt, yp).correlation if len(yt) >= 2 and np.std(yt) > 0 and np.std(yp) > 0 else float("nan")
    rho = float(rho) if np.isfinite(rho) else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": rho}


def fit_predict_ridge(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    categorical_cols: list[str] | tuple[str, ...] = (),
    alphas: np.ndarray | None = None,
    *,
    selection: tuple,
) -> tuple[float, np.ndarray]:
    """Select the penalty on the supplied inner split, then fit on the outer training rows."""
    if alphas is None:
        alphas = np.logspace(-1, 5, 13)
    cat_cols = [c for c in categorical_cols if c in X_train.columns]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    fit_idx, stop_idx, fit_y, stop_y = selection
    inner_fit = pre.fit_transform(X_train.iloc[fit_idx])
    inner_stop = pre.transform(X_train.iloc[stop_idx])
    losses = []
    for alpha in alphas:
        candidate = Ridge(alpha=alpha).fit(inner_fit, fit_y)
        losses.append(mean_squared_error(stop_y, candidate.predict(inner_stop)))
    selected_alpha = float(alphas[np.argmin(losses)])

    ridge = Ridge(alpha=selected_alpha).fit(pre.fit_transform(X_train), np.asarray(y_train, dtype=float))
    return selected_alpha, ridge.predict(pre.transform(X_val))


def compute_fold_overlap_diagnostics(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    val_sources: np.ndarray,
    group_col: str,
    ref_id_col: str,
    ref_ha1_col: str,
    test_ha1_col: str,
    test_name_col: str,
    allow_group_overlap: bool = False,
) -> dict[str, int]:
    """Summarize exact fold overlap and reference-titer availability (Items 10 & 12)."""
    train_groups = set(train_df[group_col].astype(str))
    val_groups = set(val_df[group_col].astype(str))
    if not allow_group_overlap and not train_groups.isdisjoint(val_groups):
        raise AssertionError(
            f"Outer fold leaked {len(train_groups & val_groups)} shared groups on {group_col!r}."
        )

    train_ref_ids = set(train_df[ref_id_col].astype(str))
    train_ref_ha1s = set(train_df[ref_ha1_col].astype(str))
    train_test_ha1s = set(train_df[test_ha1_col].astype(str))
    train_ordered_ha1_pairs = set(
        zip(train_df[test_ha1_col].astype(str), train_df[ref_ha1_col].astype(str))
    )

    val_ref_ids = val_df[ref_id_col].astype(str)
    val_test_ha1s = val_df[test_ha1_col].astype(str)
    val_ref_ha1s = val_df[ref_ha1_col].astype(str)

    n_val_shared_ref_id = int(val_ref_ids.isin(train_ref_ids).sum())
    n_val_test_ha1_in_train_test = int(val_test_ha1s.isin(train_test_ha1s).sum())
    n_val_test_ha1_in_train_ref_only = int(
        (val_test_ha1s.isin(train_ref_ha1s) & ~val_test_ha1s.isin(train_test_ha1s)).sum()
    )
    n_val_reciprocal_in_train = int(
        sum((r, t) in train_ordered_ha1_pairs for t, r in zip(val_test_ha1s, val_ref_ha1s))
    )

    src_counts = Counter(str(x) for x in val_sources)
    n_hom = int(src_counts.get("homologous", 0))
    n_proxy = int(src_counts.get("max_observed", 0))
    n_unscorable = int(src_counts.get("unscorable", 0))

    return {
        "n_train": int(len(train_df)),
        "n_train_groups": int(len(train_groups)),
        "n_val_total": int(len(val_df)),
        "n_val_scorable": int(len(val_df) - n_unscorable),
        "n_val_unscorable": n_unscorable,
        "n_val_groups": int(len(val_groups)),
        "n_val_named_viruses": int(val_df[test_name_col].nunique()),
        "n_val_homologous_ref": n_hom,
        "n_val_proxy_ref": n_proxy,
        "n_val_shared_ref_id": n_val_shared_ref_id,
        "n_val_test_ha1_in_train_test": n_val_test_ha1_in_train_test,
        "n_val_test_ha1_in_train_ref_only": n_val_test_ha1_in_train_ref_only,
        "n_val_reciprocal_pair_in_train": n_val_reciprocal_in_train,
    }


def assert_prediction_metric_parity(
    pred_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    group_key_col: str,
    model_pred_col_map: Mapping[str, str],
    obs_col: str = "observed_standardized_titer",
    scorable_col: str = "is_scorable",
    tol: float = 1e-9,
) -> None:
    """Assert every stored metric equals recomputed value from paired predictions within tol (Item 34)."""
    for row in metrics_df.to_dict("records"):
        mtype = str(row["model_type"])
        pred_col = model_pred_col_map.get(mtype)
        if pred_col is None or pred_col not in pred_df.columns:
            continue
        sub = pred_df[pred_df[group_key_col] == row[group_key_col]]
        if scorable_col in sub.columns:
            sub = sub[sub[scorable_col].astype(bool)]
        recomp = compute_metrics(
            sub[obs_col].to_numpy(dtype=float),
            sub[pred_col].to_numpy(dtype=float),
        )
        for metric in ("rmse", "mae", "r2", "spearman"):
            stored = float(row[metric])
            calc = float(recomp[metric])
            if np.isnan(stored) and np.isnan(calc):
                continue
            if abs(stored - calc) > tol:
                raise AssertionError(
                    f"Prediction-to-metric parity violation for {group_key_col}={row[group_key_col]}, "
                    f"model={mtype}, {metric}: stored={stored:.12f}, recomputed={calc:.12f} (diff={abs(stored - calc):.3e})"
                )


def summarize_cv_results(
    results_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    model_pred_col_map: Mapping[str, str],
    obs_col: str = "observed_standardized_titer",
    scorable_col: str = "is_scorable",
) -> pd.DataFrame:
    """Build explicit fold-mean, fold-SD/range, pooled-OOF, and iteration summary table (Item 16)."""
    assert_prediction_metric_parity(
        pred_df=oof_df,
        metrics_df=results_df,
        group_key_col="fold",
        model_pred_col_map=model_pred_col_map,
        obs_col=obs_col,
        scorable_col=scorable_col,
    )

    scorable_oof = oof_df[oof_df[scorable_col].astype(bool)].copy() if scorable_col in oof_df.columns else oof_df.copy()
    n_scorable = int(len(scorable_oof))
    n_unscorable = int(len(oof_df) - n_scorable)

    rows = []
    for model_type, grp in results_df.groupby("model_type", sort=True):
        grp = grp.sort_values("fold")
        pred_col = model_pred_col_map.get(str(model_type))
        if pred_col and pred_col in scorable_oof.columns:
            pooled = compute_metrics(
                scorable_oof[obs_col].to_numpy(dtype=float),
                scorable_oof[pred_col].to_numpy(dtype=float),
            )
        else:
            pooled = {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "spearman": float("nan")}

        iters = grp["best_iteration"].to_numpy(dtype=float) if "best_iteration" in grp.columns else np.zeros(len(grp))
        rows.append(
            {
                "model_type": str(model_type),
                "n_folds": int(len(grp)),
                "n_scorable_oof": n_scorable,
                "n_unscorable_oof": n_unscorable,
                "rmse_fold_mean": float(grp["rmse"].mean()),
                "rmse_fold_sd": float(grp["rmse"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "rmse_fold_min": float(grp["rmse"].min()),
                "rmse_fold_max": float(grp["rmse"].max()),
                "rmse_pooled_oof": float(pooled["rmse"]),
                "mae_fold_mean": float(grp["mae"].mean()),
                "mae_fold_sd": float(grp["mae"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "mae_pooled_oof": float(pooled["mae"]),
                "r2_fold_mean": float(grp["r2"].mean()),
                "r2_fold_sd": float(grp["r2"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "r2_pooled_oof": float(pooled["r2"]),
                "spearman_fold_mean": float(grp["spearman"].mean()),
                "spearman_fold_sd": float(grp["spearman"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "spearman_fold_min": float(grp["spearman"].min()),
                "spearman_fold_max": float(grp["spearman"].max()),
                "spearman_pooled_oof": float(pooled["spearman"]),
                "best_iteration_mean": float(np.mean(iters)),
                "best_iteration_sd": float(np.std(iters, ddof=1)) if len(iters) > 1 else 0.0,
                "best_iteration_min": int(np.min(iters)),
                "best_iteration_max": int(np.max(iters)),
                "best_iterations_per_fold": ",".join(str(int(x)) for x in iters),
            }
        )
    return pd.DataFrame(rows)


def cluster_bootstrap_contrasts(
    oof_df: pd.DataFrame,
    group_col: str,
    obs_col: str,
    contrasts: list[tuple[str, str, str, str]],
    scorable_col: str = "is_scorable",
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired 95% cluster-bootstrap intervals over held-out HA1 groups for headline contrasts (Item 16).

    `contrasts` is a list of `(contrast_name, model_a_label, pred_col_a, pred_col_b)`.
    Reports point estimate (pooled OOF) and 95% CI for:
      delta_rmse = rmse(A) - rmse(B)   (negative favors A)
      delta_spearman = spearman(A) - spearman(B)   (positive favors A)
    """
    work = oof_df[oof_df[scorable_col].astype(bool)].copy() if scorable_col in oof_df.columns else oof_df.copy()
    work = work.reset_index(drop=True)
    y = work[obs_col].to_numpy(dtype=float)

    # Pre-index row indices per cluster group for fast vectorized bootstrap resampling.
    group_indices: list[np.ndarray] = [
        idx.to_numpy(dtype=int) for _, idx in work.groupby(group_col, sort=True).groups.items()
    ]
    n_clusters = len(group_indices)
    if n_clusters < 2:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    boot_cluster_draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))

    # Precompute cluster counts per bootstrap replicate (n_boot x n_clusters)
    cluster_weights = np.zeros((n_boot, n_clusters), dtype=int)
    for b in range(n_boot):
        cluster_weights[b] = np.bincount(boot_cluster_draws[b], minlength=n_clusters)

    # Pre-aggregate per-cluster squared errors & counts for exact O(n_boot * n_clusters) RMSE bootstrap!
    cluster_n = np.array([len(ix) for ix in group_indices], dtype=float)
    row_to_cluster = np.empty(len(work), dtype=int)
    for c_idx, ix in enumerate(group_indices):
        row_to_cluster[ix] = c_idx

    rows = []
    for contrast_name, label_a, col_a, col_b in contrasts:
        if col_a not in work.columns or col_b not in work.columns:
            continue
        pa = work[col_a].to_numpy(dtype=float)
        pb = work[col_b].to_numpy(dtype=float)
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue

        m_a = compute_metrics(y, pa)
        m_b = compute_metrics(y, pb)
        point_d_rmse = m_a["rmse"] - m_b["rmse"]
        point_d_rho = m_a["spearman"] - m_b["spearman"]

        se_a_by_c = np.bincount(row_to_cluster, weights=(y - pa) ** 2, minlength=n_clusters)
        se_b_by_c = np.bincount(row_to_cluster, weights=(y - pb) ** 2, minlength=n_clusters)
        tot_n = cluster_weights @ cluster_n
        boot_rmse_a = np.sqrt((cluster_weights @ se_a_by_c) / tot_n)
        boot_rmse_b = np.sqrt((cluster_weights @ se_b_by_c) / tot_n)
        boot_d_rmse = boot_rmse_a - boot_rmse_b

        # For Spearman, resample rows by cluster (2000 draws is ~1-2s on 24k rows with rank)
        boot_d_rho = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            w_c = cluster_weights[b]
            nz = np.flatnonzero(w_c)
            # Repeat cluster indices according to multiplicity
            idx_list = [group_indices[c] for c in nz for _ in range(int(w_c[c]))]
            sel = np.concatenate(idx_list)
            ra = spearmanr(y[sel], pa[sel]).correlation
            rb = spearmanr(y[sel], pb[sel]).correlation
            boot_d_rho[b] = float(ra - rb) if np.isfinite(ra) and np.isfinite(rb) else np.nan

        rows.append(
            {
                "contrast": contrast_name,
                "model_a": label_a,
                "pred_col_a": col_a,
                "pred_col_b": col_b,
                "n_clusters": n_clusters,
                "n_scorable_rows": int(len(work)),
                "n_boot": n_boot,
                "rmse_a_pooled": m_a["rmse"],
                "rmse_b_pooled": m_b["rmse"],
                "delta_rmse_point": point_d_rmse,
                "delta_rmse_ci_low": float(np.nanpercentile(boot_d_rmse, 2.5)),
                "delta_rmse_ci_high": float(np.nanpercentile(boot_d_rmse, 97.5)),
                "spearman_a_pooled": m_a["spearman"],
                "spearman_b_pooled": m_b["spearman"],
                "delta_spearman_point": point_d_rho,
                "delta_spearman_ci_low": float(np.nanpercentile(boot_d_rho, 2.5)),
                "delta_spearman_ci_high": float(np.nanpercentile(boot_d_rho, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def _shannon_entropy_bits(chars: list[str]) -> float:
    standard = [c for c in chars if c in set("ACDEFGHIKLMNPQRSTVWY")]
    if not standard:
        return 0.0
    counts = Counter(standard)
    total = float(len(standard))
    probs = np.array([v / total for v in counts.values()], dtype=float)
    return float(-np.sum(probs * np.log2(probs)))


def compute_outcome_free_site_controls(
    df: pd.DataFrame,
    change_cols: list[str],
    virus_ha1_col: str = "virus_ha1_sequence",
    serum_ha1_col: str = "serum_ha1_sequence",
) -> pd.DataFrame:
    """Compute outcome-free mismatch frequency, weighted & unique-HA1 entropy, polymorphism, and MAF (Items 22-23)."""
    n_sites = len(change_cols)
    v_seqs = df[virus_ha1_col].astype(str).tolist()
    s_seqs = df[serum_ha1_col].astype(str).tolist()
    unique_v_seqs = sorted(set(v_seqs))
    unique_all_seqs = sorted(set(v_seqs) | set(s_seqs))
    std_set = set("ACDEFGHIKLMNPQRSTVWY")

    rows = []
    for idx in range(n_sites):
        site = idx + 1
        col = f"change_{site}"
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        mismatch_freq = float(vals.mean()) if len(vals) > 0 else 0.0
        n_resolved_pairs = int(len(vals))

        # Assay-weighted test-virus residue distribution across modeled rows
        v_chars_all = [seq[idx] for seq in v_seqs if len(seq) > idx and seq[idx] in std_set]
        s_chars_all = [seq[idx] for seq in s_seqs if len(seq) > idx and seq[idx] in std_set]
        combined_chars = v_chars_all + s_chars_all
        ent_assay_weighted = _shannon_entropy_bits(v_chars_all)
        ent_pair_weighted = _shannon_entropy_bits(combined_chars)

        # Unweighted unique test-virus HA1 sequence distribution
        v_chars_uniq = [seq[idx] for seq in unique_v_seqs if len(seq) > idx and seq[idx] in std_set]
        all_chars_uniq = [seq[idx] for seq in unique_all_seqs if len(seq) > idx and seq[idx] in std_set]
        ent_unique_ha1 = _shannon_entropy_bits(v_chars_uniq)

        # Polymorphism and minor allele frequency (1 - major allele freq) across all unique modeled HA1s & assay pairs
        counts_pair = Counter(combined_chars)
        total_pair = sum(counts_pair.values())
        maf_assay = (1.0 - max(counts_pair.values()) / total_pair) if total_pair > 0 else 0.0
        counts_uniq = Counter(all_chars_uniq)
        total_uniq = sum(counts_uniq.values())
        maf_unique = (1.0 - max(counts_uniq.values()) / total_uniq) if total_uniq > 0 else 0.0
        n_distinct_aa = len(counts_uniq)

        rows.append(
            {
                "site": site,
                "n_resolved_pairs": n_resolved_pairs,
                "n_distinct_aa": n_distinct_aa,
                "is_polymorphic": bool(n_distinct_aa >= 2),
                "maf_unique_ha1": float(maf_unique),
                "maf_assay_weighted": float(maf_assay),
                "is_maf_ge_1pct": bool(maf_unique >= 0.01),
                "mismatch_frequency": mismatch_freq,
                "assay_weighted_entropy": ent_assay_weighted,
                "pair_weighted_entropy": ent_pair_weighted,
                "unique_ha1_entropy": ent_unique_ha1,
            }
        )

    out = pd.DataFrame(rows)
    out["mismatch_rank"] = out["mismatch_frequency"].rank(method="average", ascending=False)
    out["assay_weighted_entropy_rank"] = out["assay_weighted_entropy"].rank(method="average", ascending=False)
    out["unique_ha1_entropy_rank"] = out["unique_ha1_entropy"].rank(method="average", ascending=False)
    return out


def compute_top30_collinearity_diagnostic(
    df: pd.DataFrame,
    top_sites: list[int],
) -> tuple[dict[str, object], pd.DataFrame]:
    """Compute pairwise |phi| (Pearson |r| on binary change_k columns) among leading sites (Item 29)."""
    cols = [f"change_{int(s)}" for s in top_sites if f"change_{int(s)}" in df.columns]
    mat = df[cols].apply(pd.to_numeric, errors="coerce")
    corr = mat.corr(method="pearson").abs()

    pair_rows = []
    for i in range(len(cols)):
        s1 = int(cols[i].split("_")[1])
        for j in range(i + 1, len(cols)):
            s2 = int(cols[j].split("_")[1])
            val = float(corr.iloc[i, j]) if pd.notna(corr.iloc[i, j]) else 0.0
            pair_rows.append({"site_a": s1, "site_b": s2, "abs_phi": val})

    pairs_df = pd.DataFrame(pair_rows).sort_values(["abs_phi", "site_a", "site_b"], ascending=[False, True, True]).reset_index(drop=True)
    vals = pairs_df["abs_phi"].to_numpy(dtype=float) if not pairs_df.empty else np.array([], dtype=float)
    summary = {
        "n_sites": int(len(cols)),
        "n_pairs": int(len(vals)),
        "max_abs_phi": float(np.max(vals)) if len(vals) else 0.0,
        "median_abs_phi": float(np.median(vals)) if len(vals) else 0.0,
        "p90_abs_phi": float(np.percentile(vals, 90)) if len(vals) else 0.0,
        "n_pairs_ge_0.5": int(np.sum(vals >= 0.5)),
        "n_pairs_ge_0.7": int(np.sum(vals >= 0.7)),
        "n_pairs_ge_0.9": int(np.sum(vals >= 0.9)),
        "n_exact_duplicate_pairs": int(np.sum(vals >= 0.999999)),
        "top_10_pairs": pairs_df.head(10).to_dict("records"),
    }
    return summary, pairs_df
