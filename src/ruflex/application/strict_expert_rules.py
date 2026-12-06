"""Apply mandatory bounds to a verified trained model and persist its trace."""
from __future__ import annotations

import json
import io
import pickle
import zipfile
from dataclasses import dataclass
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import torch

from ruflex._paths import filesystem_path
from ruflex.application.artifacts import ArtifactMetadata, ArtifactRecord, ArtifactRef, ArtifactStore
from ruflex.application.datasets import load_dataset_contract, load_split_contract, row_identity
from ruflex.application.model_runtime import predict_persisted_run
from ruflex.application.training import (
    _atomic_write_text,
    _ensure_validation_policy_selection_open,
    _split_identity,
    load_training_run,
)
from ruflex.core.enums import NormalizationMode
from ruflex.data.datasets import DatasetConfig, NormalizationArtifact, TabularDataset
from ruflex.domain.strict_expert_rules import ExpertBound, ExpertFineTuneConfig, ExpertModelRevision, ExpertPrediction, validate_bounds
from ruflex.domain.training import TrainingRun
from ruflex.models.base import RuFLEXModel
from ruflex.models.flat_nf.model import FlatNeuroFuzzyModel
from ruflex.models.specs import ShallowModelSpec
from ruflex.runtime.compatibility import resolve_run_adapter
from ruanfis.trainer import EpochRecord, FuzzyTrainer, TrainingConfig


def _root(root: Path, run_id: UUID) -> Path:
    return filesystem_path(root) / "analyses" / "strict-expert-rules" / str(run_id)


def _legacy_gaussian_checkpoint(run: TrainingRun) -> bool:
    return run.model_kind == 'flat_neuro_fuzzy' and run.model_spec.get('membership_kind', 'gaussian') == 'gaussian'


def _source(root: Path, run_id: UUID) -> TrainingRun:
    run = load_training_run(root, run_id)
    adapters = {'flat_neuro_fuzzy': 'native_flat_neuro_fuzzy',
                'deep_fuzzy_feature_learning': 'native_deep_fuzzy_feature_learning'}
    if run.run_id != run_id or run.task != "regression" or run.model_kind not in adapters:
        raise ValueError("Expert bounds require a supported native neuro-fuzzy regression run.")
    identity = resolve_run_adapter(run).descriptor.identity
    if (identity.key, identity.version, identity.provider) != (adapters[run.model_kind], "1", "ruflex.builtin"):
        raise ValueError("Expert bounds require the corresponding native neuro-fuzzy adapter.")
    if not run.preprocessing_artifact_sha256 or not run.split.split_identity or not run.dataset_fingerprint:
        raise ValueError("The training run must have frozen preprocessing and split provenance.")
    if run.model_kind == 'flat_neuro_fuzzy':
        from ruflex.models.flat_nf.membership import validate_run_membership
        validate_run_membership(run)
        if run.model_spec.get('membership_kind', 'gaussian') not in {'gaussian', 'sigmoid'}:
            raise ValueError('Continuation requires Gaussian or Sigmoid membership.')
    else:
        binding = {'split_identity': run.split.split_identity, 'split_seed': run.split_seed,
                   'training_seed': run.training_seed, 'preprocessing_identity': run.preprocessing_artifact_sha256}
        if run.model_spec.get('topology_version') != 1 or run.model_spec.get('fit_binding') != binding:
            raise ValueError('Deep continuation requires the original native topology and fit binding.')
    return run


def _preprocessing(root: Path, run: TrainingRun) -> dict:
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as source:
        payload = json.load(source)
    if not isinstance(payload, dict) or not isinstance(payload.get('categorical_encoding', {}), dict):
        raise ValueError('Frozen preprocessing metadata must be a valid object.')
    if (
        payload.get("normalization") != run.normalization
        or payload.get("feature_columns") != run.feature_columns
        or payload.get("dataset_fingerprint") != run.dataset_fingerprint
        or payload.get("dataset_artifact_sha256") != run.dataset_artifact_sha256
        or payload.get("categorical_encoding", {}).get("columns", [])
    ):
        raise ValueError("Expert bounds require the frozen numeric preprocessing of the original run.")
    return payload


def _read_revision(root: Path, run: TrainingRun, revision_id: UUID) -> ExpertModelRevision:
    path = _root(root, run.run_id) / "revisions" / f"{revision_id}.json"
    revision = ExpertModelRevision.model_validate_json(path.read_text(encoding="utf-8"))
    if (
        revision.revision_id != revision_id
        or revision.source_run_id != run.run_id
        or revision.source_model_sha256 != run.model_artifact_sha256
        or revision.preprocessing_sha256 != run.preprocessing_artifact_sha256
        or revision.split_identity != run.split.split_identity
    ):
        raise ValueError("Expert revision provenance does not match the source run.")
    validate_bounds(revision.rules, run.feature_columns)
    verification = ArtifactStore(root).verify(ArtifactRef(sha256=revision.model_sha256))
    if not verification.valid:
        raise ValueError(f"Expert revision {revision_id}: {verification.message}")
    return revision


def _effective_fine_tune_config(run: TrainingRun, config: ExpertFineTuneConfig | None) -> ExpertFineTuneConfig:
    return ExpertFineTuneConfig.model_validate(config) if config is not None else ExpertFineTuneConfig(
        learning_rate=run.learning_rate, batch_size=run.batch_size, patience=run.patience)


def _root_fine_tune_binding(run: TrainingRun) -> dict:
    """Pin the original input for new root requests, including queued jobs."""
    return {"model_sha256": run.model_artifact_sha256,
            "preprocessing_sha256": run.preprocessing_artifact_sha256,
            "dataset_sha256": run.dataset_artifact_sha256,
            "split_identity": run.split.split_identity}


def _check_epochs(epochs: int) -> None:
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError('Epoch count must be between 1 and 100.')


def _check_parent(
    run: TrainingRun, revision: ExpertModelRevision, parent: ExpertModelRevision | None,
) -> None:
    summary = revision.fine_tuning_summary
    config = revision.fine_tuning_config
    # Old revisions have no requested-config field and retain the original contract.
    expected = config if config is not None else run
    if config is not None and (summary is None or revision.fine_tuning_epochs is None):
        raise ValueError('Fine-tuning configuration requires a completed training summary.')
    if summary is not None and (
        revision.fine_tuning_epochs is None or summary.epochs_ran > revision.fine_tuning_epochs
        or summary.learning_rate != expected.learning_rate or summary.batch_size != expected.batch_size
        or summary.patience != expected.patience
    ):
        raise ValueError('Fine-tuning summary does not match the frozen training configuration.')
    if revision.parent_revision_id is not None and (parent is None or parent.created_at >= revision.created_at):
        raise ValueError("Expert revision parent is missing or inconsistent.")
    if revision.schema_version == 3:
        from ruflex.application.native_edit_checkpoint import OVERLAY_PRODUCER
        expected_producer = ('ruflex.studio.native_parameter_edit/v1' if _legacy_gaussian_checkpoint(run)
                             else OVERLAY_PRODUCER)
        if revision.audit.producer != expected_producer:
            raise ValueError('Native parameter edit representation does not match the model family.')
        if (revision.audit.binding.parent_model_sha256 != (parent.model_sha256 if parent else run.model_artifact_sha256)
                or revision.rules != (parent.rules if parent else ())):
            raise ValueError('Native edit changed its parent binding or inherited bounds.')
        return
    if revision.fine_tuning_epochs is not None:
        if parent is None:
            if revision.schema_version != 2 or revision.parent_revision_id is not None:
                raise ValueError("Fine-tuned revision requires a saved parent or explicit schema-2 root.")
        elif parent.rules != revision.rules:
            raise ValueError("Fine-tuned revision does not preserve the parent's expert rules.")
        if revision.schema_version == 2 and revision.model_sha256 == (
                parent.model_sha256 if parent else run.model_artifact_sha256):
            raise ValueError("Warm-start must publish a distinct model artifact.")
    elif revision.model_sha256 != (parent.model_sha256 if parent else run.model_artifact_sha256):
        raise ValueError("An expert rule edit must preserve its source model artifact.")


def _revision(root: Path, run: TrainingRun, revision_id: UUID) -> ExpertModelRevision:
    revision = _read_revision(root, run, revision_id)
    chain = [revision]
    seen = {revision.revision_id}
    while chain[-1].parent_revision_id is not None:
        pid = chain[-1].parent_revision_id
        if pid in seen:
            raise ValueError('Cyclic expert revision chain.')
        seen.add(pid)
        chain.append(_read_revision(root, run, pid))
    if any(child.schema_version == 3 for child in chain):
        from ruflex.application.native_parameter_preview import _selection
        _selection(root, run.run_id, revision_id)
    else:
        parent = None
        for child in reversed(chain):
            _check_parent(run, child, parent)
            if child.fine_tuning_epochs is not None:
                _verify_fine_tune_artifact(root, run, child, parent)
            parent = child
    return revision


def _recover_fine_tune_revision(
    root: Path, run_id: UUID, output_id: UUID, parent_id: UUID | None, epochs: int,
    config: ExpertFineTuneConfig | None = None,
) -> ExpertModelRevision:
    """Validate an already published local child against the requested training.

    The revision alone is not a training receipt: check the existing artifact
    lineage and metadata inside the hash-verified local tensor bundle. Never
    call the trainer or accept external ZIP packages here.
    """
    _check_epochs(epochs)
    run = _source(root, run_id)
    if parent_id is None and config is None:
        raise ValueError('A root fine-tuning receipt requires its effective configuration.')
    _preprocessing(root, run)
    child = _revision(root, run, output_id)
    if (child.parent_revision_id != parent_id or child.fine_tuning_epochs != epochs
            or child.fine_tuning_summary is None):
        raise ValueError('Published revision does not match the fine-tuning request.')
    if (config is not None and child.fine_tuning_config != config) or (
            config is None and child.fine_tuning_config is not None
            and child.fine_tuning_config != _effective_fine_tune_config(run, None)):
        raise ValueError('Published revision configuration does not match the fine-tuning request.')
    parent = _revision(root, run, parent_id) if parent_id is not None else None
    _verify_fine_tune_artifact(root, run, child, parent)
    return child


def _native_weights(data: bytes) -> dict:
    """Accept the data-only torch.save format produced by the native adapter."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [name.partition('/')[2] for name in archive.namelist()]
            if names.count('data.pkl') != 1 or 'constants.pkl' in names or any(n.startswith('code/') for n in names):
                raise ValueError('Expected a native tensor checkpoint.')
        value = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if not isinstance(value, dict) or not isinstance(value.get('config'), dict) or not isinstance(value.get('state_dict'), dict):
            raise ValueError('Invalid native tensor checkpoint.')
        return value
    except (zipfile.BadZipFile, pickle.UnpicklingError, EOFError, IndexError, TypeError, RuntimeError) as error:
        raise ValueError('Cannot read native tensor checkpoint.') from error


def _verify_fine_tune_artifact(root: Path, run: TrainingRun, child: ExpertModelRevision,
                               parent: ExpertModelRevision | None, *, generator: torch.Generator | None = None) -> None:
    """Verify the existing local child artifact binding, independently of a request receipt."""
    if generator is None:
        generator = torch.Generator(device="cpu")
    # _revision checks run/split/preprocessing and inherited rules, including IDs.
    # The artifact's producer/parents and embedded metadata additionally bind
    # the actual child bytes, not just the revision JSON.
    _check_parent(run, child, parent)
    input_sha = parent.model_sha256 if parent else run.model_artifact_sha256
    rules = parent.rules if parent else ()
    store = ArtifactStore(root)
    ref = ArtifactRef(sha256=child.model_sha256)
    with store.open(ref) as stream:
        data = stream.read()
    from hashlib import sha256
    if sha256(data).hexdigest() != ref.sha256:
        raise ValueError('Published fine-tuning model bytes do not match their SHA-256.')
    record = ArtifactRecord.model_validate_json(store._record(ref.sha256).read_bytes())
    if (record.source_kind != 'generated' or record.media_type != 'application/x-pytorch-model'
            or record.producer != {'component': 'ruflex.application.strict_expert_rules', 'version': '1'}
            or record.parent_artifacts != [input_sha, run.preprocessing_artifact_sha256]):
        raise ValueError('Published fine-tuning model has inconsistent artifact parents or producer.')
    expected = {'source_run_id': str(run.run_id), 'parent_revision_id': str(parent.revision_id) if parent else None,
                'split_identity': run.split.split_identity,
                'expert_rules': [rule.model_dump(mode='json') for rule in rules]}
    extended = not _legacy_gaussian_checkpoint(run)
    if extended:
        expected.update(_continuation_metadata(run))
    if extended or child.schema_version == 2 or (parent and parent.schema_version == 3):
        expected['revision_schema_version'] = child.schema_version
        expected['input_model_sha256'] = input_sha
    if child.fine_tuning_config is not None:
        expected['fine_tuning_config'] = {'epochs': child.fine_tuning_epochs,
                                          **child.fine_tuning_config.model_dump(mode='json')}
    try:
        bundle = _native_weights(data)
        metadata = bundle.get('metadata') if isinstance(bundle, dict) else None
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if (not isinstance(metadata, dict)
                or (child.fine_tuning_config is None and 'fine_tuning_config' in metadata)
                or any(key not in metadata or canonical(metadata[key]) != canonical(value)
                       for key, value in expected.items())
                or canonical([rule.model_dump(mode='json') for rule in child.rules]) != canonical(expected['expert_rules'])):
            raise ValueError('Published fine-tuning bundle metadata does not match its source and inherited rules.')
    except (pickle.UnpicklingError, EOFError, TypeError, KeyError, RuntimeError, OverflowError) as error:
        raise ValueError('Published fine-tuning bundle cannot be verified safely.') from error
    if extended or child.schema_version == 2 or (parent and parent.schema_version == 3):
        # A new root continuation must not silently change architecture or dtype.
        from ruflex.application.native_rule_inspection import _structure_hash
        _preprocessing(root, run)
        source = _load_empty_bounds_model(root, run, input_sha, generator=generator).backend_model
        candidate = _load_empty_bounds_model(root, run, child.model_sha256, generator=generator).backend_model
        if _structure_hash(source) != _structure_hash(candidate):
            raise ValueError('Warm-start model structure does not match its frozen input.')


def _save_revision(root: Path, revision: ExpertModelRevision) -> ExpertModelRevision:
    path = _root(root, revision.source_run_id) / "revisions" / f"{revision.revision_id}.json"
    _atomic_write_text(path, revision.model_dump_json(indent=2))
    return revision


def _project_prediction(
    base: float, rules: tuple[ExpertBound, ...], inputs: dict[str, float],
) -> tuple[float, tuple[UUID, ...]]:
    active = tuple(rule for rule in rules if rule.matches(inputs[rule.feature]))
    lower = max((rule.value for rule in active if rule.bound == "lower"), default=-float("inf"))
    upper = min((rule.value for rule in active if rule.bound == "upper"), default=float("inf"))
    return min(max(base, lower), upper), tuple(rule.rule_id for rule in active)


def expert_history(root: Path, run_id: UUID) -> dict:
    run = _source(root, run_id)
    _preprocessing(root, run)
    verification = ArtifactStore(root).verify(ArtifactRef(sha256=run.model_artifact_sha256))
    if not verification.valid:
        raise ValueError(verification.message)
    if not _legacy_gaussian_checkpoint(run):
        _load_empty_bounds_model(root, run, run.model_artifact_sha256)
    path = _root(root, run_id)
    revisions = {
        identifier: _read_revision(root, run, identifier)
        for identifier in (UUID(item.stem) for item in (path / "revisions").glob("*.json"))
    }
    for revision in revisions.values():
        parent = revisions.get(revision.parent_revision_id)
        _check_parent(run, revision, parent)
        if revision.schema_version == 3:
            from ruflex.application.native_parameter_preview import _selection
            _selection(root, run_id, revision.revision_id)
        elif revision.fine_tuning_epochs is not None:
            _verify_fine_tune_artifact(root, run, revision, parent)

    predictions = []
    for item in (path / "predictions").glob("*.json"):
        prediction = ExpertPrediction.model_validate_json(item.read_text(encoding="utf-8"))
        revision = revisions.get(prediction.revision_id)
        if (
            prediction.prediction_id != UUID(item.stem)
            or prediction.source_run_id != run_id
            or (prediction.revision_id is not None and revision is None)
            or prediction.model_sha256 != (revision.model_sha256 if revision else run.model_artifact_sha256)
            or set(prediction.inputs) != set(run.feature_columns)
        ):
            raise ValueError("Saved expert prediction provenance is inconsistent.")
        expected = _project_prediction(prediction.base_prediction, revision.rules if revision else (), prediction.inputs)
        if expected != (prediction.final_prediction, prediction.matched_rule_ids):
            raise ValueError("Saved expert prediction does not match its mandatory rules.")
        predictions.append(prediction)
    return {
        "revisions": sorted(revisions.values(), key=lambda item: (item.created_at, item.revision_id), reverse=True),
        "predictions": sorted(predictions, key=lambda item: (item.created_at, item.prediction_id), reverse=True),
    }


def save_expert_bounds(
    root: Path, run_id: UUID, rules: tuple[ExpertBound, ...], parent_id: UUID | None,
    *, output_id: UUID | None = None,
) -> ExpertModelRevision:
    run = _source(root, run_id)
    if not rules:
        raise ValueError('Saving mandatory bounds requires at least one rule; removing the last bound is not supported.')
    validate_bounds(rules, run.feature_columns)
    _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    parent = _revision(root, run, parent_id) if parent_id is not None else None
    digest = parent.model_sha256 if parent else run.model_artifact_sha256
    _preprocessing(root, run)
    verification = ArtifactStore(root).verify(ArtifactRef(sha256=digest))
    if not verification.valid:
        raise ValueError(verification.message)
    if not _legacy_gaussian_checkpoint(run):
        _load_empty_bounds_model(root, run, digest)
    return _save_revision(root, ExpertModelRevision(
        revision_id=output_id or uuid4(),
        source_run_id=run_id,
        source_model_sha256=run.model_artifact_sha256,
        model_sha256=digest,
        preprocessing_sha256=run.preprocessing_artifact_sha256,
        split_identity=run.split.split_identity,
        parent_revision_id=parent_id,
        rules=rules,
    ))


def _continuation_metadata(run: TrainingRun) -> dict:
    if run.model_kind == 'deep_fuzzy_feature_learning':
        return {'format': 'ruflex.deep-nf/v1', 'adapter_version': '1', 'task': run.task,
                'feature_columns': run.feature_columns, **run.model_spec['fit_binding']}
    return {'membership_kind': 'sigmoid', 'fit_binding': run.model_spec['fit_binding'],
            'task': run.task, 'feature_columns': run.feature_columns}


def _deep_revision_spec(run: TrainingRun, config: dict) -> dict:
    return {**{k: v for k, v in run.model_spec.items() if k != 'model_kind'}, 'trained_config': config}


def _load_model(root: Path, run: TrainingRun, digest: str, *,
                require_exact_parameters: bool = False, generator: torch.Generator | None = None) -> RuFLEXModel:
    if not _legacy_gaussian_checkpoint(run):
        from ruflex.application.native_edit_checkpoint import OVERLAY_MEDIA_TYPE
        record = ArtifactRecord.model_validate_json(ArtifactStore(root)._record(digest).read_bytes())
        if record.media_type == OVERLAY_MEDIA_TYPE or record.producer == {
                'component': 'ruflex.studio.native_parameter_edit', 'version': '2'}:
            from ruflex.application.native_parameter_commit import restore_overlay
            return restore_overlay(root, run, digest, generator=generator)
    if run.model_kind == 'deep_fuzzy_feature_learning':
        from hashlib import sha256
        from ruflex.models.deep_fuzzy_feature_learning.model import DeepFuzzyFeatureLearningModel
        from ruflex.models.specs import HierarchicalModelSpec
        from ruflex.runtime.contracts import PredictionRequest
        from ruflex.runtime.deep_nf import load_deep
        with ArtifactStore(root).open(ArtifactRef(sha256=digest)) as source:
            data = source.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError('Deep checkpoint bytes do not match their SHA-256.')
        payload = _native_weights(data)
        spec = run.model_spec if digest == run.model_artifact_sha256 else _deep_revision_spec(run, payload['config'])
        model = DeepFuzzyFeatureLearningModel(HierarchicalModelSpec.from_dict(run.model_spec))
        model.backend_model = load_deep(PredictionRequest(task=run.task, feature_names=tuple(run.feature_columns),
            features=np.zeros((1, len(run.feature_columns))), artifact=data, model_spec=spec,
            preprocessing_identity=run.preprocessing_artifact_sha256),
            generator=generator if generator is not None else torch.Generator(device='cpu'), require_exact_parameters=True)
        return model
    model = FlatNeuroFuzzyModel(ShallowModelSpec.from_dict(run.model_spec))
    with TemporaryDirectory(prefix="ruflex-expert-") as directory:
        bundle = Path(directory) / "model.pt"
        with ArtifactStore(root).open(ArtifactRef(sha256=digest)) as source:
            bundle.write_bytes(source.read())
        if run.model_spec.get('membership_kind') == 'sigmoid':
            # A continuation is a separate artifact, not a replacement TrainingRun.
            # Reuse the product loader, including the internal checkpoint checksum,
            # exact tensor/config replay, original fit binding and membership axes.
            from hashlib import sha256
            from ruflex.models.flat_nf.membership import load_product_flat_model
            data = bundle.read_bytes()
            if sha256(data).hexdigest() != digest:
                raise ValueError('Sigmoid checkpoint bytes do not match their SHA-256.')
            try:
                payload = _native_weights(data)
                spec = dict(run.model_spec)
                if digest != run.model_artifact_sha256:
                    spec['trained_config'] = payload['config']
                model = load_product_flat_model(bundle, spec,
                    preprocessing_identity=run.preprocessing_artifact_sha256,
                    task=run.task, feature_names=run.feature_columns,
                    generator=generator if generator is not None else torch.Generator(device='cpu'))
                if next(model.backend_model.parameters()).dtype != torch.float32:
                    raise ValueError('Sigmoid continuation requires a native float32 checkpoint.')
            except (pickle.UnpicklingError, EOFError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError) as error:
                raise ValueError('Sigmoid checkpoint cannot be inspected exactly.') from error
        elif require_exact_parameters:
            # Inspection must not describe silently cast checkpoint tensors as
            # exact stored parameters. The normal inference loader is unchanged.
            from hashlib import sha256
            from ruanfis.serialization import deserialize_model_config
            data = bundle.read_bytes()
            if sha256(data).hexdigest() != digest:
                raise ValueError('Native inspection model bytes do not match their SHA-256.')
            try:
                payload = _native_weights(data)
                restored = deserialize_model_config(payload['config'], generator=generator)
                state = payload['state_dict']
                expected = restored.state_dict()
                if state.keys() != expected.keys() or any(
                    state[key].dtype != value.dtype or state[key].shape != value.shape
                    for key, value in expected.items()
                ):
                    raise ValueError('Native checkpoint dtype/shape does not match the supported model structure.')
                restored.load_state_dict(state)
                model.backend_model = restored
            except (pickle.UnpicklingError, EOFError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError) as error:
                raise ValueError('Native checkpoint cannot be inspected exactly.') from error
        else:
            model.load_bundle(bundle)
    return model


def _load_empty_bounds_model(root: Path, run: TrainingRun, digest: str, *,
                             generator: torch.Generator | None = None) -> RuFLEXModel:
    """Exact stored weights, original topology, finite tensors."""
    model = _load_model(root, run, digest, require_exact_parameters=True, generator=generator)
    if digest == run.model_artifact_sha256:
        record = ArtifactRecord.model_validate_json(ArtifactStore(root)._record(digest).read_bytes())
        if (record.source_kind != 'generated' or record.media_type != 'application/x-pytorch-model'
                or record.parent_artifacts != [run.dataset_artifact_sha256, run.preprocessing_artifact_sha256]
                    + ([run.initialization_artifact_sha256] if run.initialization_artifact_sha256 else [])):
            raise ValueError('Original model artifact does not match its frozen dataset and preprocessing.')
    backend = model.backend_model
    if run.model_kind == 'deep_fuzzy_feature_learning':
        spec = model.spec
        if (backend.input_dim != len(run.feature_columns) or backend.input_dim != spec.input_dim
                or backend.decision_input_mode != spec.decision_input_mode or len(backend.stages) != len(spec.stages)
                or backend.decision_layer.output_dim != 1 or spec.decision_layer.output_dim != 1):
            raise ValueError('Deep warm-start requires the original scalar regression topology.')
        for stage, declared in zip(backend.stages, spec.stages, strict=True):
            if stage.name != declared.name or len(stage.blocks) != len(declared.blocks):
                raise ValueError('Deep warm-start stage topology mismatch.')
            for block, expected in zip(stage.blocks, declared.blocks, strict=True):
                if (block.name != expected.name or tuple(block.input_indices.tolist()) != expected.input_indices
                        or block.output_dim != expected.n_concepts
                        or tuple(v.name for v in block.block.variables) != tuple(v.name for v in expected.variables)
                        or tuple(block.block.output_names) != expected.concept_names):
                    raise ValueError('Deep warm-start block topology mismatch.')
        if (backend.decision_layer.name != spec.decision_layer.name
                or tuple(v.name for v in backend.decision_layer.variables) != tuple(v.name for v in spec.decision_layer.variables)
                or tuple(backend.decision_layer.output_names) != spec.decision_layer.output_names):
            raise ValueError('Deep warm-start decision topology mismatch.')
        return model
    spec = ShallowModelSpec.from_dict(run.model_spec)
    if (backend.input_dim != spec.input_dim or spec.input_dim != len(run.feature_columns)
            or backend.decision_input_mode != 'final_only' or len(backend.stages) != 1
            or len(backend.stages[0].blocks) != 1 or backend.decision_layer.output_dim != 1
            or spec.decision_layer.output_dim != 1):
        raise ValueError('Warm-start requires the frozen scalar regression model structure.')
    stage = backend.stages[0]
    block = stage.blocks[0]
    decision = backend.decision_layer
    if (stage.name != spec.stage_name or block.name != spec.feature_block.name
            or tuple(block.input_indices.tolist()) != spec.feature_block.input_indices
            or block.output_dim != spec.feature_block.n_concepts
            or decision.name != spec.decision_layer.name
            or tuple(v.name for v in block.block.variables) != tuple(v.name for v in spec.feature_block.variables)
            or tuple(v.name for v in decision.variables) != tuple(v.name for v in spec.decision_layer.variables)
            or not all(torch.isfinite(value).all().item() for value in backend.state_dict().values())):
        raise ValueError('Warm-start model structure or stored tensors do not match the frozen run.')
    return model


@dataclass(frozen=True)
class ExpertMatrixResult:
    """One explicit model version; raw inputs remain binary64 for predicates."""

    model_sha256: str
    base_predictions: tuple[float, ...]
    final_predictions: tuple[float, ...]
    matched_rule_ids: tuple[tuple[UUID, ...], ...]


def predict_expert_matrix(
    root: Path, run_id: UUID, revision_id: UUID | None,
    rows: list[dict[str, float]],
) -> ExpertMatrixResult:
    """Replay a batch without writing evidence or fitting preprocessing."""
    # ArtifactStore creates its directories on construction. Inference must
    # reject damaged storage rather than repair it, even in a read-only session.
    storage = filesystem_path(Path(root).resolve())
    if not (storage / "artifacts" / "sha256").is_dir() or not (storage / "objects" / "artifacts").is_dir():
        raise FileNotFoundError("The frozen artifact storage is missing.")
    run = _source(root, run_id)
    if not rows:
        raise ValueError("Supply at least one prediction row.")
    for index, inputs in enumerate(rows, 1):
        if set(inputs) != set(run.feature_columns) or not all(isfinite(value) for value in inputs.values()):
            raise ValueError(f"Row {index}: supply one finite raw numeric value for every model feature.")
    revision = _revision(root, run, revision_id) if revision_id is not None else None
    digest = revision.model_sha256 if revision else run.model_artifact_sha256
    _preprocessing(root, run)
    normalization = NormalizationArtifact.from_dict(run.normalization)
    matrix = normalization.transform_array(np.array([
        [inputs[column] for column in run.feature_columns] for inputs in rows
    ], dtype=np.float64))
    if not np.isfinite(matrix).all() or (np.abs(matrix) > np.finfo(np.float32).max).any():
        raise ValueError("The normalized input is outside the supported numeric range.")
    if not _legacy_gaussian_checkpoint(run):
        # The original adapter is bound to the original trained_config. Use the
        # verified selected revision directly rather than pretending it is that run.
        model = _load_empty_bounds_model(root, run, digest)
        values = np.asarray(model.predict(matrix), dtype=float).reshape(-1)
        if values.size != len(rows) or not np.isfinite(values).all():
            raise ValueError('Native revision returned invalid predictions.')
        base = tuple(float(value) for value in values)
    else:
        replay = run.model_copy(update={"model_artifact_sha256": digest})
        base = tuple(float(value) for value in predict_persisted_run(root, replay, matrix).prediction)
    projected = tuple(
        _project_prediction(value, revision.rules if revision else (), inputs)
        for value, inputs in zip(base, rows, strict=True)
    )
    return ExpertMatrixResult(digest, base, tuple(item[0] for item in projected),
                              tuple(item[1] for item in projected))


def predict_expert(
    root: Path, run_id: UUID, revision_id: UUID | None, inputs: dict[str, float],
    *, output_id: UUID | None = None,
) -> ExpertPrediction:
    prediction = predict_expert_matrix(root, run_id, revision_id, [inputs])
    result = ExpertPrediction(
        prediction_id=output_id or uuid4(),
        source_run_id=run_id,
        revision_id=revision_id,
        model_sha256=prediction.model_sha256,
        inputs=inputs,
        base_prediction=prediction.base_predictions[0],
        final_prediction=prediction.final_predictions[0],
        matched_rule_ids=prediction.matched_rule_ids[0],
    )
    path = _root(root, run_id) / "predictions" / f"{result.prediction_id}.json"
    _atomic_write_text(path, result.model_dump_json(indent=2))
    return result


def fine_tune_expert(
    root: Path, run_id: UUID, revision_id: UUID | None, epochs: int, *,
    output_id: UUID | None = None,
    config: ExpertFineTuneConfig | None = None,
    expected_root_binding: dict | None = None,
    publish: Callable[[ExpertModelRevision], ExpertModelRevision] | None = None,
    epoch_observer: Callable[[EpochRecord, int], None] | None = None,
) -> ExpertModelRevision:
    _check_epochs(epochs)
    run = _source(root, run_id)
    if revision_id is None:
        actual = _root_fine_tune_binding(run)
        if expected_root_binding is not None and expected_root_binding != actual:
            raise ValueError('Original training input no longer matches the reserved root request.')
        expected_root_binding = actual
    elif expected_root_binding is not None:
        raise ValueError('A root binding cannot select a saved revision.')
    config = _effective_fine_tune_config(run, config)
    revision = _revision(root, run, revision_id) if revision_id is not None else None
    rules = revision.rules if revision else ()
    schema_version = 1 if rules else 2
    input_sha = revision.model_sha256 if revision else run.model_artifact_sha256
    split_identity = run.split.split_identity
    _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    split = original_numeric_split(root, run, split_identity)
    store = ArtifactStore(root)

    extended = not _legacy_gaussian_checkpoint(run)
    exact_parent = extended or schema_version == 2 or (revision is not None and revision.schema_version == 3)
    model = (_load_empty_bounds_model(root, run, input_sha) if exact_parent
             else _load_model(root, run, input_sha))
    trainer = FuzzyTrainer(model.backend_model, TrainingConfig(
        task_type="regression",
        max_epochs=epochs,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        patience=config.patience,
        shuffle=False,
        device="cpu",
    ))
    training = trainer.fit(
        torch.as_tensor(split.train_features, dtype=torch.float32),
        torch.as_tensor(split.train_targets, dtype=torch.float32),
        torch.as_tensor(split.validation_features, dtype=torch.float32),
        torch.as_tensor(split.validation_targets, dtype=torch.float32),
        **({"epoch_observer": epoch_observer} if epoch_observer is not None else {}),
    )
    if training.validation_loss is None or not isfinite(training.validation_loss):
        raise ValueError("Fine-tuning produced a non-finite validation loss.")
    if expected_root_binding is not None and expected_root_binding != _root_fine_tune_binding(_source(root, run_id)):
        raise ValueError('Original training input changed before warm-start publication.')
    _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
    with TemporaryDirectory(prefix="ruflex-expert-") as directory:
        bundle = Path(directory) / "model.pt"
        native_metadata = _continuation_metadata(run) if extended else {}
        if run.model_kind == 'deep_fuzzy_feature_learning':
            from ruanfis.serialization import serialize_model_config
            native_metadata['model_spec'] = _deep_revision_spec(run, serialize_model_config(model.backend_model))
        model.save_bundle(bundle, metadata={
            "source_run_id": str(run.run_id),
            "parent_revision_id": str(revision_id) if revision_id is not None else None,
            "split_identity": split_identity,
            "expert_rules": [rule.model_dump(mode="json") for rule in rules],
            **native_metadata,
            **({"revision_schema_version": schema_version, "input_model_sha256": input_sha} if exact_parent else {}),
            "fine_tuning_config": {"epochs": epochs, **config.model_dump(mode="json")},
        })
        artifact = store.ingest_file(bundle, metadata=ArtifactMetadata(
            media_type="application/x-pytorch-model",
            source_kind="generated",
            original_name="expert-deep-neuro-fuzzy.pt" if run.model_kind == 'deep_fuzzy_feature_learning' else "expert-flat-neuro-fuzzy.pt",
            parent_artifacts=[input_sha, run.preprocessing_artifact_sha256],
            producer={"component": "ruflex.application.strict_expert_rules", "version": "1"},
        ))
    result = ExpertModelRevision(
        schema_version=schema_version,
        revision_id=output_id or uuid4(),
        source_run_id=run.run_id,
        source_model_sha256=run.model_artifact_sha256,
        model_sha256=artifact.sha256,
        preprocessing_sha256=run.preprocessing_artifact_sha256,
        split_identity=split_identity,
        parent_revision_id=revision_id,
        rules=rules,
        fine_tuning_epochs=epochs,
        fine_tuning_config=config,
        fine_tuning_summary={
            "epochs_ran": training.epochs_ran, "best_epoch": training.best_epoch,
            "validation_loss": training.validation_loss,
            "learning_rate": config.learning_rate, "batch_size": config.batch_size,
            "patience": config.patience, "shuffle": False, "device": "cpu",
        },
    )
    if exact_parent:
        _verify_fine_tune_artifact(root, run, result, revision)
    return publish(result) if publish else _save_revision(root, result)


def original_dataset_frame(root: Path, run: TrainingRun):
    store = ArtifactStore(root)
    metadata = next((record for record in store.list_records() if record.sha256 == run.dataset_artifact_sha256), None)
    if metadata is None:
        raise ValueError('Original dataset artifact metadata is missing.')
    with store.open(ArtifactRef(sha256=run.dataset_artifact_sha256)) as stream:
        return pd.read_excel(stream) if 'spreadsheet' in metadata.media_type else pd.read_csv(stream)


def original_numeric_split(root: Path, run: TrainingRun, split_identity: str, *, require_active_dataset=True):
    """Reproduce the frozen numeric split without fitting a different contract."""
    contract = load_dataset_contract(root)
    if require_active_dataset and (
        contract.dataset_fingerprint != run.dataset_fingerprint
        or contract.source_artifact_sha256 != run.dataset_artifact_sha256
    ):
        raise ValueError("Reopen the original dataset revision before fine-tuning.")
    frozen = load_split_contract(root, run.split.split_contract_id) if run.split.split_contract_id else None
    split = TabularDataset.from_dataframe(original_dataset_frame(root, run)).split(DatasetConfig(
        target_column=run.target,
        feature_columns=tuple(run.feature_columns),
        validation_fraction=run.split.validation_fraction,
        test_fraction=run.split.test_fraction,
        normalization=NormalizationMode(run.normalization["mode"]),
        fill_missing="median",
        random_state=run.split.split_seed if run.split.split_seed is not None else run.seed,
        explicit_split_source_rows=None if frozen is None else frozen.role_source_rows,
    ))
    split_id = frozen.split_identity if frozen else _split_identity(run.dataset_fingerprint, split)
    preprocessing = _preprocessing(root, run)
    fit_rows = sorted(row_identity(run.dataset_fingerprint, int(index)) for index in split.train_indices)
    if (
        split_id != split_identity
        or split.normalization.to_dict() != run.normalization
        or split.imputation_values != preprocessing["imputation_values"]
        or fit_rows != preprocessing["fit_case_identities"]
        or split.categorical_feature_columns
        or not len(split.validation_indices)
    ):
        raise ValueError("The original numeric TRAIN/VALIDATION split and preprocessing could not be reproduced.")

    return split
