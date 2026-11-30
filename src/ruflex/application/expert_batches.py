"""Bounded CSV inference and separate frozen-VALIDATION expert evidence."""
import csv
import hashlib
import io
import json
from math import isfinite
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np

from ruflex.application.artifacts import ArtifactMetadata, ArtifactRef, ArtifactStore
from ruflex.application.strict_expert_rules import (
    _root, _source, _revision, _preprocessing, _project_prediction, original_numeric_split, original_dataset_frame, predict_expert_matrix,
)
from ruflex.application.training import _atomic_write_text, _baseline_metrics, _ensure_validation_policy_selection_open
from ruflex.application.datasets import row_identity
from ruflex.domain.expert_batch import ExpertBatch

MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_ROWS = 10000


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _rules(revision):
    return [rule.model_dump(mode='json') for rule in revision.rules] if revision else []


def parse_prediction_csv(text: str, features: list[str]) -> list[dict[str, float]]:
    if len(text.encode('utf-8')) > MAX_CSV_BYTES:
        raise ValueError('CSV exceeds 2 MiB.')
    try:
        reader = csv.reader(io.StringIO(text.lstrip('\ufeff')), strict=True)
        header = next(reader, None)
        if not header or len(set(header)) != len(header) or set(header) != set(features):
            raise ValueError('CSV must contain each model feature exactly once, without extra columns.')
        rows = []
        for number, values in enumerate(reader, 2):
            if len(rows) >= MAX_ROWS:
                raise ValueError('CSV exceeds 10000 prediction rows.')
            if len(values) != len(header):
                raise ValueError(f'CSV row {number}: column count does not match the header.')
            sample = {}
            for name, value in zip(header, values, strict=True):
                try:
                    numeric = float(value)
                    if not isfinite(numeric):
                        raise ValueError()
                except ValueError as error:
                    raise ValueError(f'CSV row {number}, feature {name}: expected a finite number.') from error
                sample[name] = numeric
            rows.append(sample)
    except csv.Error as error:
        raise ValueError(f'Malformed CSV: {error}') from error
    if not rows:
        raise ValueError('CSV contains no prediction rows.')
    return rows


def _create(root, run_id, revision_id, kind, rows, case_ids=None, targets=None,
            source=None, split_identity=None, output_id=None):
    run = _source(root, run_id)
    revision = _revision(root, run, revision_id) if revision_id else None
    predictions = predict_expert_matrix(root, run_id, revision_id, rows)
    inputs_hash = _hash(rows)
    identifier = output_id or uuid4()
    result = ExpertBatch(
        batch_id=identifier, source_run_id=run_id, revision_id=revision_id, kind=kind,
        model_sha256=predictions.model_sha256, preprocessing_sha256=run.preprocessing_artifact_sha256,
        rules_sha256=_hash(_rules(revision)), inputs_sha256=inputs_hash,
        source_artifact_sha256=source, split_identity=split_identity, inputs=rows,
        case_ids=case_ids or [f'expert-input:{inputs_hash}:{index}' for index in range(len(rows))],
        base_predictions=list(predictions.base_predictions), final_predictions=list(predictions.final_predictions),
        matched_rule_ids=list(predictions.matched_rule_ids), targets=targets,
        base_metrics=_baseline_metrics('regression', np.array(targets), np.array(predictions.base_predictions)) if targets is not None else None,
        final_metrics=_baseline_metrics('regression', np.array(targets), np.array(predictions.final_predictions)) if targets is not None else None,
    )
    path = _root(root, run_id) / 'batches' / f'{identifier}.json'
    if kind == 'validation':
        _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    _atomic_write_text(path, result.model_dump_json(indent=2))
    return result


def predict_csv(root: Path, run_id: UUID, revision_id: UUID | None, text: str, *, output_id=None) -> ExpertBatch:
    run = _source(root, run_id)
    rows = parse_prediction_csv(text, run.feature_columns)
    # Validate the full input before storing its immutable source artifact.
    source = ArtifactStore(root).ingest_bytes(text.encode('utf-8'), metadata=ArtifactMetadata(
        media_type='text/csv', source_kind='imported', original_name='expert-prediction-input.csv',
        producer={'component': 'ruflex.application.expert_batches', 'version': '1'},
    ))
    return _create(root, run_id, revision_id, 'csv', rows, source=source.sha256, output_id=output_id)


def evaluate_expert_validation(root: Path, run_id: UUID, revision_id: UUID, *, output_id=None) -> ExpertBatch:
    run = _source(root, run_id)
    _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    revision = _revision(root, run, revision_id)
    split = original_numeric_split(root, run, revision.split_identity)
    if len(split.validation_indices) < 2:
        raise ValueError('VALIDATION requires at least two rows for regression metrics.')
    if len(split.validation_indices) > MAX_ROWS:
        raise ValueError('VALIDATION exceeds the supported 10000-row limit.')
    frame = original_dataset_frame(root, run)
    rows = [{column: float(frame.iloc[int(index)][column]) for column in run.feature_columns}
            for index in split.validation_indices]
    targets = [float(value) for value in np.asarray(split.validation_targets).reshape(-1)]
    case_ids = [row_identity(run.dataset_fingerprint, int(index)) for index in split.validation_indices]
    _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    return _create(root, run_id, revision_id, 'validation', rows, targets=targets, case_ids=case_ids,
                   split_identity=revision.split_identity, output_id=output_id)


def load_expert_batch(root: Path, run_id: UUID, identifier: UUID) -> ExpertBatch:
    run = _source(root, run_id)
    _preprocessing(root, run)
    verification = ArtifactStore(root).verify(ArtifactRef(sha256=run.model_artifact_sha256))
    if not verification.valid:
        raise ValueError(verification.message)
    path = _root(root, run_id) / 'batches' / f'{identifier}.json'
    result = ExpertBatch.model_validate_json(path.read_text(encoding='utf-8'))
    revision = _revision(root, run, result.revision_id) if result.revision_id else None
    if (result.batch_id != identifier or result.source_run_id != run_id
        or result.model_sha256 != (revision.model_sha256 if revision else run.model_artifact_sha256)
        or result.preprocessing_sha256 != run.preprocessing_artifact_sha256
        or result.rules_sha256 != _hash(_rules(revision)) or result.inputs_sha256 != _hash(result.inputs)):
        raise ValueError('Expert batch provenance does not match its frozen version and inputs.')
    n = len(result.inputs)
    if any(len(values) != n for values in [result.case_ids, result.base_predictions,
                                         result.final_predictions, result.matched_rule_ids]):
        raise ValueError('Expert batch row counts do not align.')
    if len(set(result.case_ids)) != n or any(set(row) != set(run.feature_columns) for row in result.inputs):
        raise ValueError('Expert batch row or feature identities are invalid.')
    for i, row in enumerate(result.inputs):
        if _project_prediction(result.base_predictions[i], revision.rules if revision else (), row) != (
                result.final_predictions[i], result.matched_rule_ids[i]):
            raise ValueError('Expert batch forecast violates its saved mandatory rules.')
    if result.kind == 'csv':
        if result.source_artifact_sha256 is None:
            raise ValueError('Expert batch CSV source is missing.')
        with ArtifactStore(root).open(ArtifactRef(sha256=result.source_artifact_sha256)) as stream:
            source_rows = parse_prediction_csv(stream.read().decode('utf-8'), run.feature_columns)
        if source_rows != result.inputs or result.case_ids != [f'expert-input:{result.inputs_sha256}:{i}' for i in range(n)]:
            raise ValueError('Expert batch inputs do not match their source CSV.')
        if result.targets is not None or result.base_metrics is not None or result.final_metrics is not None:
            raise ValueError('Inference-only CSV must not carry evaluation targets or metrics.')
    else:
        if result.revision_id is None or result.split_identity != run.split.split_identity or result.targets is None or len(result.targets) != n:
            raise ValueError('Expert validation is missing its frozen split or targets.')
        split = original_numeric_split(root, run, result.split_identity, require_active_dataset=False)
        frame = original_dataset_frame(root, run)
        expected_rows = [{name: float(frame.iloc[int(index)][name]) for name in run.feature_columns}
                         for index in split.validation_indices]
        expected_ids = [row_identity(run.dataset_fingerprint, int(index)) for index in split.validation_indices]
        if (result.inputs != expected_rows or result.case_ids != expected_ids
            or result.targets != [float(value) for value in np.asarray(split.validation_targets).reshape(-1)]):
            raise ValueError('Expert validation rows or targets do not match original VALIDATION.')
        for predictions, metrics in [(result.base_predictions, result.base_metrics), (result.final_predictions, result.final_metrics)]:
            if _baseline_metrics('regression', np.array(result.targets), np.array(predictions)) != metrics:
                raise ValueError('Expert validation metrics do not match saved forecasts.')
    return result


def expert_batch_csv(result: ExpertBatch, features: list[str]) -> str:
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['case_id', *features, 'base_prediction', 'final_prediction', 'matched_rule_ids'])
    for index, row in enumerate(result.inputs):
        writer.writerow([result.case_ids[index], *(row[name] for name in features),
                         result.base_predictions[index], result.final_predictions[index],
                         json.dumps([str(value) for value in result.matched_rule_ids[index]])])
    return buffer.getvalue()
