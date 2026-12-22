"""Select boosting rounds using only the outer training groups and inner-training references."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def scorable_assay_folds(df, group_col, n_splits, target_builder):
    """Yield original row positions and standardized readings for eligible historical assays."""
    groups = df[group_col].astype(str)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        outer_groups = groups.iloc[train_idx]
        if not set(outer_groups).isdisjoint(groups.iloc[test_idx]):
            raise AssertionError(f"Overlap between outer folds on {group_col!r}")
        train_y, test_y = target_builder(df.iloc[train_idx], df.iloc[test_idx])[:2]
        train_ok, test_ok = np.isfinite(train_y), np.isfinite(test_y)
        yield train_idx[train_ok], test_idx[test_ok], train_y[train_ok], test_y[test_ok], outer_groups


def inner_selection(
    train_df,
    group_col: str,
    baseline_fitter,
    target_builder=None,
    target_col: str = "standardized_titer",
    random_state: int = 42,
    outer_groups=None,
):
    """Refit inner reference titers and nuisance effects inside a grouped 80/20 split.

    Enforces strict group disjointness between inner fit and stopping partitions
    (Item 12). When `target_builder(fit_df, stop_df)` is supplied (Item 10),
    inner standardized targets are recomputed using ONLY `fit_df` raw titers,
    and any unscorable `stop_df` rows are excluded from the early-stopping eval set.
    Supply the original outer training groups when the input frame has already
    been restricted to scorable assays, so both reference rules hold out the same groups.
    """
    groups = train_df[group_col].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    partition_groups = groups if outer_groups is None else outer_groups.astype(str)
    _, held_out = next(splitter.split(partition_groups, groups=partition_groups))
    stop_mask = groups.isin(partition_groups.iloc[held_out]).to_numpy()
    fit_idx, stop_idx = np.flatnonzero(~stop_mask), np.flatnonzero(stop_mask)

    fit_groups = set(groups.iloc[fit_idx])
    stop_groups = set(groups.iloc[stop_idx])
    if not fit_groups.isdisjoint(stop_groups):
        raise AssertionError(
            f"Inner split leaked {len(fit_groups & stop_groups)} shared groups on {group_col!r}."
        )

    fit_df = train_df.iloc[fit_idx].copy()
    stop_df = train_df.iloc[stop_idx].copy()

    if target_builder is not None:
        fit_std, stop_std = target_builder(fit_df, stop_df)[:2]
        fit_scorable = np.isfinite(fit_std)
        stop_scorable = np.isfinite(stop_std)
        fit_idx = fit_idx[fit_scorable]
        stop_idx = stop_idx[stop_scorable]
        fit_df = fit_df.iloc[fit_scorable].copy()
        stop_df = stop_df.iloc[stop_scorable].copy()
        fit_df[target_col] = fit_std[fit_scorable]
        stop_df[target_col] = stop_std[stop_scorable]
        if len(fit_df) == 0 or len(stop_df) == 0:
            raise ValueError("Inner selection left zero scorable rows in fit or stop partition.")

    fit_base, stop_base = baseline_fitter(fit_df, stop_df)[:2]
    return (
        fit_idx,
        stop_idx,
        fit_df[target_col].to_numpy(dtype=float) - fit_base,
        stop_df[target_col].to_numpy(dtype=float) - stop_base,
    )


def fit_selected_model(X_train, y_train, params, selection, categorical_cols=()):
    """Choose rounds internally, then refit on all outer training observations."""
    fit_idx, stop_idx, fit_target, stop_target = selection
    selector = lgb.LGBMRegressor(**params)
    selector.fit(
        X_train.iloc[fit_idx],
        fit_target,
        eval_set=[(X_train.iloc[stop_idx], stop_target)],
        categorical_feature=list(categorical_cols),
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    selected_params = dict(params)
    selected_params["n_estimators"] = int(selector.best_iteration_ or params["n_estimators"])
    model = lgb.LGBMRegressor(**selected_params)
    model.fit(X_train, np.asarray(y_train), categorical_feature=list(categorical_cols))
    return model
