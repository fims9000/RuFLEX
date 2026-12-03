"""Canonical persisted TrainingRun inference through its exact runtime adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ruflex.application.artifacts import ArtifactIntegrityError, ArtifactRef, ArtifactStore
from ruflex.domain.training import TrainingRun
from ruflex.runtime.compatibility import resolve_run_adapter
from ruflex.runtime.contracts import PredictionRequest, PredictionResult
from ruflex.runtime.registry import RuntimeRegistry, builtin_runtime_registry
from ruflex.runtime.errors import RuntimeIncompatibleError


def predict_persisted_run(
    project_root: Path,
    run: TrainingRun,
    normalized_features: np.ndarray,
    *,
    registry: RuntimeRegistry | None = None,
) -> PredictionResult:
    """Load and replay one frozen artifact; never fit or dispatch on model_kind."""
    matrix = np.asarray(normalized_features, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != len(run.feature_columns):
        raise RuntimeIncompatibleError("Persisted model inference input does not match the frozen feature order.")
    if not run.preprocessing_artifact_sha256:
        raise RuntimeIncompatibleError("Persisted model inference requires its frozen preprocessing identity.")
    from ruflex.models.flat_nf.membership import validate_run_membership
    validate_run_membership(run)
    adapter = resolve_run_adapter(run, registry=registry or builtin_runtime_registry())
    with ArtifactStore(project_root).open(ArtifactRef(sha256=run.model_artifact_sha256)) as handle:
        result = adapter.predict(PredictionRequest(
            task=run.task,
            feature_names=tuple(run.feature_columns),
            features=matrix,
            artifact=handle.read(),
            model_spec=run.model_spec,
            preprocessing_identity=run.preprocessing_artifact_sha256,
        ))
    _validate_prediction_result(result, task=run.task, expected_count=matrix.shape[0])
    return result


def _validate_prediction_result(result: PredictionResult, *, task: str, expected_count: int) -> None:
    prediction = np.asarray(result.prediction, dtype=float).reshape(-1)
    if prediction.size != expected_count or not np.all(np.isfinite(prediction)):
        raise RuntimeIncompatibleError("Model adapter returned missing, misaligned, or non-finite predictions.")
    if task != "binary_classification":
        return
    probability = None if result.probability is None else np.asarray(result.probability, dtype=float).reshape(-1)
    raw = None if result.raw_score is None else np.asarray(result.raw_score, dtype=float).reshape(-1)
    if probability is None and raw is None:
        raise RuntimeIncompatibleError("Binary model adapter replay must return a raw score or probability.")
    if probability is not None and (probability.size != expected_count or not np.all(np.isfinite(probability)) or np.any((probability < 0.0) | (probability > 1.0))):
        raise RuntimeIncompatibleError("Model adapter returned invalid binary probabilities.")
    if raw is not None and (raw.size != expected_count or not np.all(np.isfinite(raw))):
        raise RuntimeIncompatibleError("Model adapter returned invalid binary raw scores.")
    if probability is not None and raw is not None:
        raw_probability = 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))
        if not np.allclose(probability, raw_probability, rtol=1e-10, atol=1e-12):
            raise RuntimeIncompatibleError("Model adapter raw scores and probabilities use inconsistent class semantics.")


def raw_prediction(result: PredictionResult, *, task: str) -> np.ndarray:
    """Return the historical RuFLEX raw-score semantics for frozen replay."""
    if task == "regression":
        return np.asarray(result.prediction, dtype=float).reshape(-1)
    if result.raw_score is not None:
        return np.asarray(result.raw_score, dtype=float).reshape(-1)
    if result.probability is None:
        raise RuntimeIncompatibleError("Binary model adapter replay must return a raw score or probability.")
    probability = np.clip(np.asarray(result.probability, dtype=float).reshape(-1), 1e-12, 1.0 - 1e-12)
    return np.log(probability / (1.0 - probability))


def probability_prediction(result: PredictionResult, *, task: str) -> np.ndarray:
    """Return binary probabilities from the same adapter result used everywhere."""
    if task != "binary_classification":
        raise RuntimeIncompatibleError("Probability prediction is only defined for binary classification.")
    if result.probability is not None:
        return np.asarray(result.probability, dtype=float).reshape(-1)
    if result.raw_score is None:
        raise RuntimeIncompatibleError("Binary model adapter replay must return a raw score or probability.")
    raw = np.asarray(result.raw_score, dtype=float).reshape(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))


def frozen_validation_inputs(project_root: Path, run: TrainingRun, *, numeric_only: bool = False) -> tuple[list[int], np.ndarray]:
    """Apply the persisted TRAIN-fitted transform to the exact saved
    VALIDATION row IDs, never fit a scaler or access TEST for a prediction.
    """
    try:
        frame, preprocessor, _, _, rows, _, _ = _frozen_replay_provenance(project_root, run)
        if numeric_only and preprocessor.get("categorical_encoding", {}).get("columns"):
            raise RuntimeIncompatibleError("Validation replay requires numeric features.")
        return rows, _apply_frozen_preprocessing(frame, run, rows, preprocessor)
    except RuntimeIncompatibleError:
        raise
    except (ArtifactIntegrityError, OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise RuntimeIncompatibleError(f"Validation replay frozen provenance is missing or damaged: {error}") from error


def _apply_frozen_preprocessing(frame, run: TrainingRun, rows: list[int], preprocessor: dict) -> np.ndarray:
    """Shared replay of the fitted transform; select the authorized rows first."""
    from ruflex.data.datasets import NormalizationArtifact

    frame = frame.loc[rows, run.feature_columns].copy()
    imputation = preprocessor["imputation_values"]
    if set(imputation) != set(run.feature_columns):
        raise RuntimeIncompatibleError("Replay requires every frozen TRAIN imputation value.")
    encoding = preprocessor.get("categorical_encoding", {})
    categorical = encoding.get("columns", [])
    if categorical and (encoding.get("kind") != "ordinal" or encoding.get("unknown_value") != -1.0
                        or not set(categorical) <= set(run.feature_columns) or set(encoding.get("categories", {})) != set(categorical)):
        raise RuntimeIncompatibleError("Unsupported frozen categorical encoding.")
    for column in run.feature_columns:
        values = frame[column].fillna(imputation[column])
        frame[column] = (values.astype(str).map(encoding["categories"][column]).fillna(-1.0).astype(float)
                         if column in categorical else values)
    normalization = NormalizationArtifact.from_dict(preprocessor["normalization"])
    if list(normalization.feature_columns) != run.feature_columns:
        raise RuntimeIncompatibleError("Frozen normalization feature order is incompatible.")
    normalized = normalization.transform_frame(frame)
    if normalized.shape != (len(rows), len(run.feature_columns)) or not np.isfinite(normalized).all():
        raise RuntimeIncompatibleError("Frozen replay produced misaligned or non-finite inputs.")
    return normalized


def _frozen_replay_provenance(project_root: Path, run: TrainingRun):
    """Resolve and validate saved role identities and their model/transform binding."""
    import json
    from ruflex.application.artifacts import ArtifactRecord
    from ruflex.application.datasets import (
        _split_identity, load_dataset_contract, load_dataset_frame,
        load_split_contract, load_transform_pipeline_contract, row_identity,
    )

    contract = load_dataset_contract(project_root)
    if (contract.dataset_fingerprint != run.dataset_fingerprint
        or contract.source_artifact_sha256 != run.dataset_artifact_sha256
        or contract.feature_columns != run.feature_columns
        or contract.target != run.target or contract.task != run.task):
        raise RuntimeIncompatibleError("Frozen replay requires the original dataset and feature order.")
    if not all((run.split.split_identity, run.transform_pipeline_id, run.preprocessing_artifact_sha256)):
        raise RuntimeIncompatibleError("Frozen replay requires frozen split provenance and TRAIN-fitted preprocessing; retrain or inspect the existing explanation.")
    pipeline = load_transform_pipeline_contract(project_root, run.transform_pipeline_id)
    if (pipeline.split_contract_id != run.split.split_contract_id
        or pipeline.preprocessing_artifact_sha256 != run.preprocessing_artifact_sha256
        or pipeline.feature_order != run.feature_columns
        or any(step.artifact_identity != run.preprocessing_artifact_sha256 for step in pipeline.steps)):
        raise RuntimeIncompatibleError("Frozen replay has an incompatible transform/split binding.")
    store = ArtifactStore(project_root)
    with store.open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as handle:
        preprocessor = json.load(handle)
    # A valid but unrelated replacement preprocessor must not be accepted.
    model_ref = ArtifactRef(sha256=run.model_artifact_sha256)
    verification = store.verify(model_ref)
    if not verification.valid:
        raise RuntimeIncompatibleError(verification.message)
    model_record = ArtifactRecord.model_validate_json((store.metadata_root / f"{model_ref.sha256}.json").read_text(encoding="utf-8"))
    if not {contract.source_artifact_sha256, run.preprocessing_artifact_sha256} <= set(model_record.parent_artifacts):
        raise RuntimeIncompatibleError("Frozen replay preprocessing is not bound to the persisted model artifact.")
    encoding = preprocessor.get("categorical_encoding", {})
    fit_ids = preprocessor.get("fit_case_identities", [])
    if (preprocessor.get("format") != "ruflex.preprocessing/v2"
        or preprocessor.get("fit_scope") != "train_only"
        or preprocessor.get("dataset_fingerprint") != run.dataset_fingerprint
        or preprocessor.get("dataset_artifact_sha256") != run.dataset_artifact_sha256
        or preprocessor.get("feature_columns") != run.feature_columns
        or preprocessor.get("input_schema", {}).get("feature_columns") != run.feature_columns
        or preprocessor.get("output_schema", {}).get("feature_columns") != run.feature_columns
        or preprocessor.get("normalization") != run.normalization
        or run.normalization.get("feature_columns") != run.feature_columns
        or preprocessor.get("missing_value_policy") != "train_median_or_mode"
        or encoding.get("kind") != "ordinal" or encoding.get("unknown_value") != -1.0
        or len(set(encoding.get("columns", []))) != len(encoding.get("columns", []))
        or not set(encoding.get("columns", [])) <= set(run.feature_columns)
        or set(encoding.get("categories", {})) != set(encoding.get("columns", []))
        or not isinstance(fit_ids, list) or len(set(fit_ids)) != len(fit_ids)
        or len(fit_ids) != run.split.train_count or not fit_ids):
        raise RuntimeIncompatibleError("Frozen replay requires the exact compatible TRAIN-fitted preprocessor.")
    # Validate the immutable transform description against the fitted artifact.
    # Reuse the very same step construction as training (no fit or writes).
    from ruflex.application.datasets import _fitted_transform_steps
    if pipeline.steps != _fitted_transform_steps(run.feature_columns, preprocessor["imputation_values"], encoding["columns"], encoding["categories"], run.normalization, run.preprocessing_artifact_sha256):
        raise RuntimeIncompatibleError("Frozen replay transform steps differ from the fitted preprocessing artifact.")
    validation_rows = [r.source_row for r in run.prediction_preview]
    if (not validation_rows or len(validation_rows) != run.split.validation_count or None in validation_rows
        or [r.row for r in run.prediction_preview] != list(range(len(validation_rows)))
        or len(set(validation_rows)) != len(validation_rows)
        or any(r.row_identity != row_identity(contract.dataset_fingerprint, r.source_row) for r in run.prediction_preview)):
        raise RuntimeIncompatibleError("Frozen replay validation identities are incomplete or incompatible.")
    # Load the verified source; only authorized rows will be transformed.
    frame = load_dataset_frame(project_root)
    split = None
    if min(run.split.train_count, run.split.validation_count) < 1 or run.split.test_count < 0:
        raise RuntimeIncompatibleError("Frozen replay has invalid partition counts.")
    if run.split.split_contract_id:
        split = load_split_contract(project_root, run.split.split_contract_id)
        identity_column = {"GROUP": split.group_column, "TEMPORAL": split.time_column,
            "SITE_HOLDOUT": split.site_column, "DEVICE_HOLDOUT": split.device_column,
            "SPATIAL": split.spatial_column, "REGIME": split.regime_column}.get(split.family)
        roles = split.role_source_rows
        if (str(split.split_id) != run.split.split_contract_id
            or split.split_identity != run.split.split_identity
            or split.split_identity != _split_identity(contract, family=split.family, split_seed=split.split_seed, identity_column=identity_column, role_rows=roles)
            or split.family.lower() != run.split.family or split.split_seed != run.split.split_seed
            or split.validation_fraction != run.split.validation_fraction or split.test_fraction != run.split.test_fraction
            or split.role_identity_hashes != run.split.role_identity_hashes
            or [len(roles[r]) for r in ("train", "validation", "test")] != [run.split.train_count, run.split.validation_count, run.split.test_count]
            or validation_rows != sorted(roles["validation"])
            or not set().union(*map(set, roles.values())) <= set(frame.index)):
            raise RuntimeIncompatibleError("Frozen replay has an incompatible frozen SplitContract.")
        train_rows = sorted(roles["train"])
        membership = "frozen_split_contract"
    else:
        if run.split.family != "random_holdout" or run.split.role_identity_hashes:
            raise RuntimeIncompatibleError("Frozen replay cannot prove TRAIN membership without the declared SplitContract.")
        # Match only saved TRAIN IDs against source row identities. This is
        # an identity lookup, not a reconstructed random partition.
        wanted = set(fit_ids)
        train_rows = [int(i) for i in frame.index if row_identity(contract.dataset_fingerprint, int(i)) in wanted]
        membership = "frozen_preprocessing_fit_identities"
        # New implicit runs bind the ordered validation IDs to the same
        # content-addressed preprocessing artifact used by the fitted model.
        frozen = preprocessor.get("implicit_validation_membership")
        if "implicit_validation_membership" in preprocessor:
            expected = {"split_identity": run.split.split_identity,
                        "row_identities": [r.row_identity for r in run.prediction_preview]}
            if frozen != expected:
                raise RuntimeIncompatibleError("Frozen replay validation membership differs from the fitted artifact.")
        else:
            # Legacy v2 artifacts did not independently hash VALIDATION IDs.
            # Use the original complete persisted TrainingRun as evidence, not
            # an arbitrary caller-provided preview. Do not reconstruct a split.
            from ruflex.application.training import load_training_run
            saved = load_training_run(project_root, run.run_id)
            if (saved.split != run.split or saved.prediction_preview != run.prediction_preview
                or saved.model_artifact_sha256 != run.model_artifact_sha256
                or saved.preprocessing_artifact_sha256 != run.preprocessing_artifact_sha256
                or saved.transform_pipeline_id != run.transform_pipeline_id
                or saved.dataset_fingerprint != run.dataset_fingerprint
                or saved.dataset_artifact_sha256 != run.dataset_artifact_sha256
                or saved.feature_columns != run.feature_columns or saved.normalization != run.normalization):
                raise RuntimeIncompatibleError("Frozen replay legacy validation evidence differs from the saved TrainingRun.")

        if (run.split.train_count + run.split.validation_count + run.split.test_count > len(frame)
            or not set(validation_rows) <= set(frame.index)):
            raise RuntimeIncompatibleError("Frozen replay implicit split counts/identities are incompatible.")
    if (set(train_rows) & set(validation_rows)
        or len(train_rows) != run.split.train_count
        or {row_identity(contract.dataset_fingerprint, i) for i in train_rows} != set(fit_ids)):
        raise RuntimeIncompatibleError("Frozen replay TRAIN rows do not match the fitted artifact.")
    return frame, preprocessor, pipeline, train_rows, validation_rows, membership, encoding


def frozen_training_background(project_root: Path, run: TrainingRun, *, maximum: int) -> tuple[np.ndarray, dict]:
    """Select only proven TRAIN source rows and apply the persisted transform.

    Runs with implicit random holdout can still prove TRAIN membership using
    the content-addressed v2 fit identities and saved validation identities.
    The ordered legacy split hash is not reconstructed by re-splitting.
    No TEST feature/target matrix is constructed or passed to a model.
    """
    if maximum < 1:
        raise RuntimeIncompatibleError("XAI background size must be positive.")
    from ruflex.application.datasets import row_identity
    try:
        frame, preprocessor, pipeline, train_rows, _, membership, encoding = _frozen_replay_provenance(project_root, run)
        selected = train_rows
        if len(selected) > maximum:
            rng = np.random.default_rng(run.seed + 1907)
            selected = [train_rows[int(i)] for i in np.sort(rng.choice(len(train_rows), size=maximum, replace=False))]
        values = _apply_frozen_preprocessing(frame, run, selected, preprocessor)
        provenance = {
            "protocol": "frozen_train_source_rows/v2", "membership": membership,
            "selection": "ascending_source_row; numpy.default_rng(seed+1907); without_replacement; sorted_positions",
            "seed": run.seed + 1907, "maximum": maximum, "count": len(selected),
            "source_rows": selected, "row_identities": [row_identity(run.dataset_fingerprint, i) for i in selected],
            "run_id": str(run.run_id), "dataset_fingerprint": run.dataset_fingerprint,
            "dataset_artifact_sha256": run.dataset_artifact_sha256,
            "split_contract_id": run.split.split_contract_id, "split_identity": run.split.split_identity,
            "train_role_identity_hash": run.split.role_identity_hashes.get("train"),
            "transform_pipeline_id": run.transform_pipeline_id, "pipeline_identity": pipeline.pipeline_identity,
            "preprocessing_artifact_sha256": run.preprocessing_artifact_sha256,
            "feature_order": list(run.feature_columns), "categorical_columns": list(encoding["columns"]),
        }
        return values, provenance
    except RuntimeIncompatibleError:
        raise
    except (ArtifactIntegrityError, OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise RuntimeIncompatibleError(f"XAI background frozen provenance is missing or damaged: {error}") from error


def frozen_numeric_validation_inputs(project_root: Path, run: TrainingRun) -> tuple[list[int], np.ndarray]:
    return frozen_validation_inputs(project_root, run, numeric_only=True)
