"""Read-only descriptive statistics on proven TRAIN source rows.

No preprocessing, fitting, new split or final-test evaluation is performed.
The source artifact is read to identify rows; only selected feature values enter
statistics. Targets, IDs and excluded columns never enter the matrix.
"""
from pathlib import Path
from typing import Literal
from uuid import UUID
import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from ruflex.application.datasets import (
    DatasetConfirmationError, _rows_hash, _split_identity, load_dataset_contract,
    load_dataset_frame, load_split_contract, row_identity,
)
from ruflex.application.external_prediction import _frozen_preprocessor


class FeatureStatistics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    name: str
    dtype: str
    numeric: bool
    missing_count: int
    nonfinite_count: int
    observed_count: int
    unique_count: int
    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    maximum: float | None = None


class TrainDatasetStatistics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    scope: Literal['TRAIN'] = 'TRAIN'
    dataset_fingerprint: str
    dataset_artifact_sha256: str
    split_identity: str
    split_id: UUID | None = None
    run_id: UUID | None = None
    train_identity_hash: str
    row_count: int
    features: list[FeatureStatistics]
    numeric_columns: list[str]
    correlation: list[list[float | None]]
    pair_counts: list[list[int]]


def _finite(value) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _describe(frame: pd.DataFrame) -> tuple[list[FeatureStatistics], list[str], list, list]:
    features, numeric = [], {}
    for name in frame.columns:
        values = frame[name]
        is_numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        missing = int(values.isna().sum())
        nonfinite = 0
        extra = {}
        if is_numeric:
            raw = values.to_numpy(dtype=float, na_value=np.nan)
            nonfinite = int(np.isinf(raw).sum())
            clean = pd.Series(np.where(np.isfinite(raw), raw, np.nan), index=values.index)
            numeric[name] = clean
            observed = clean.dropna()
            if len(observed):
                extra = dict(mean=_finite(observed.mean()), std=_finite(observed.std(ddof=1)),
                    minimum=_finite(observed.min()), q1=_finite(observed.quantile(.25)),
                    median=_finite(observed.median()), q3=_finite(observed.quantile(.75)), maximum=_finite(observed.max()))
        else:
            observed = values.dropna()
        features.append(FeatureStatistics(name=str(name), dtype=str(values.dtype), numeric=bool(is_numeric),
            missing_count=missing, nonfinite_count=nonfinite, observed_count=len(observed), unique_count=int(observed.nunique()), **extra))
    matrix = pd.DataFrame(numeric, index=frame.index)
    corr = matrix.corr(method='pearson', min_periods=2).to_numpy()
    present = matrix.notna().to_numpy(dtype=np.int64)
    counts = present.T @ present
    return features, list(numeric), [[_finite(x) for x in row] for row in corr], counts.tolist()


def train_dataset_statistics(root: Path, *, split_id: UUID | None = None, run_id: UUID | None = None) -> TrainDatasetStatistics:
    if (split_id is None) == (run_id is None):
        raise DatasetConfirmationError('Select exactly one saved SplitContract or TrainingRun; unrestricted source statistics are not available here.')
    contract = load_dataset_contract(root)
    frame = load_dataset_frame(root)
    if not contract.compare_schema(frame).compatible:
        raise DatasetConfirmationError('Stored dataset schema differs from the confirmed contract.')
    if run_id is not None:
        from ruflex.application.training import load_training_run

        run = load_training_run(root, run_id)
        if (run.run_id != run_id or run.dataset_fingerprint != contract.dataset_fingerprint
            or run.dataset_artifact_sha256 != contract.source_artifact_sha256
            or run.feature_columns != contract.feature_columns or run.task != contract.task or run.target != contract.target):
            raise DatasetConfirmationError('Selected run is not bound to the active dataset.')
        fitted, _ = _frozen_preprocessor(root, run)
        wanted = set(fitted['fit_case_identities'])
        rows = [int(i) for i in frame.index if row_identity(contract.dataset_fingerprint, int(i)) in wanted]
        if len(rows) != run.split.train_count or {row_identity(contract.dataset_fingerprint, i) for i in rows} != wanted:
            raise DatasetConfirmationError('Saved TRAIN identities cannot be resolved against the original source.')
        split_id = UUID(run.split.split_contract_id) if run.split.split_contract_id else None
        identity = run.split.split_identity
    else:
        split = load_split_contract(root, split_id)
        roles = split.role_source_rows
        identity_column = {'GROUP': split.group_column, 'TEMPORAL': split.time_column,
            'SITE_HOLDOUT': split.site_column, 'DEVICE_HOLDOUT': split.device_column,
            'SPATIAL': split.spatial_column, 'REGIME': split.regime_column}.get(split.family)
        if (split.split_id != split_id or split.split_identity != _split_identity(contract, family=split.family,
            split_seed=split.split_seed, identity_column=identity_column, role_rows=roles)
            or not set().union(*map(set, roles.values())) <= set(frame.index)):
            raise DatasetConfirmationError('Saved SplitContract identities are incompatible with the dataset.')
        rows = roles['train']
        identity = split.split_identity
    if not rows or not identity:
        raise DatasetConfirmationError('No proven TRAIN rows available.')
    # Select only the frozen TRAIN rows and feature columns before computing.
    stats, names, correlation, counts = _describe(frame.loc[rows, contract.feature_columns].copy())
    return TrainDatasetStatistics(dataset_fingerprint=contract.dataset_fingerprint,
        dataset_artifact_sha256=contract.source_artifact_sha256, split_identity=identity, split_id=split_id,
        run_id=run_id, train_identity_hash=_rows_hash(contract.dataset_fingerprint, rows), row_count=len(rows),
        features=stats, numeric_columns=names, correlation=correlation, pair_counts=counts)
