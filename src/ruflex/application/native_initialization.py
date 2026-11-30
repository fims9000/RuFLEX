"""Train-only Gaussian initialization for one explicitly selected native split."""
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ruanfis.bootstrap import build_bootstrapped_shallow_model
from ruanfis.serialization import deserialize_model_config, serialize_model_config
from ruflex._paths import filesystem_path
from ruflex.application.artifacts import ArtifactMetadata, ArtifactRecord, ArtifactRef, ArtifactStore
from ruflex.application.expert_requests import ExpertRequestConflict
from ruflex.application.native_parameter_preview import _allowlist, _indexed_record, _local, _number, apply_scalar_edits
from ruflex.application.native_rule_inspection import _structure_hash
from ruflex.application.runtime_training import prepare_training_inputs
from ruflex.application.training import _build_flat_spec, _ensure_validation_policy_selection_open, _preprocessing_payload, _persist_preprocessing_artifact
from ruflex.core.enums import TaskType
from ruflex.domain.native_initialization import (
    InitializationSettings as InitializationSettings,
    InitializationDraft as InitializationDraft,
    InitializedFit as InitializedFit,
)
from ruflex.domain.native_parameters import NativeScalarEdit, payload_hash
from ruflex.models.flat_nf.model import FlatNeuroFuzzyModel
from ruflex.models.specs import ShallowModelSpec
from ruflex.runtime.registry import builtin_runtime_registry
from ruflex.training.config import BootstrapOptions

KIND = 'flat_neuro_fuzzy'
ADAPTER = 'native_flat_neuro_fuzzy'
FORMAT = 'ruflex.native-gaussian-initialization/v1'
MEDIA = 'application/vnd.ruflex.native-gaussian-initialization+json'
PRODUCER = {'component': 'ruflex.application.native_initialization', 'version': '1'}
_catalog_lock = RLock()
_catalogs = OrderedDict()
_max_catalogs = 8


def _storage(root):
    root = filesystem_path(root.resolve())
    for relative in ('artifacts/sha256', 'objects/artifacts'):
        path = root / relative
        _local(root, path)
        if not path.is_dir():
            raise FileNotFoundError('Подтвердите датасет перед подготовкой начальных параметров.')
    store = ArtifactStore(root)
    _local(root, store.index_path)
    return store


def _prepared(root, settings):
    from ruflex.application.datasets import load_split_contract
    store = _storage(root)
    frozen = load_split_contract(root, settings.split_contract_id)
    adapter = builtin_runtime_registry().resolve_model_adapter(ADAPTER)
    contract, frozen, split, _, seed, _ = prepare_training_inputs(
        root, adapter, KIND, None, settings.split_seed, settings.training_seed,
        frozen.validation_fraction, frozen.test_fraction, settings.model_dump(mode='json'), str(frozen.split_id))
    _indexed_record(store, store.index_snapshot(), contract.source_artifact_sha256)
    return adapter, contract, frozen, split, seed


def _preprocessing_sha(contract, split):
    return payload_hash(_preprocessing_payload(contract, split))


def _metadata(project_id, adapter, contract, frozen, split, seed, max_rules):
    if (contract.task != 'regression' or split.categorical_feature_columns or frozen is None
            or adapter.descriptor.identity.key != ADAPTER):
        raise ValueError('Инициализация доступна для native Gaussian FlatNF, регрессии и числовых признаков с сохранённым разбиением.')
    spec = _build_flat_spec(pd.DataFrame(split.train_features, columns=split.feature_columns),
                            list(split.feature_columns), max_rules=max_rules)
    binding = dict(project_id=str(project_id), adapter=adapter.descriptor.identity.canonical_key,
        dataset_contract_sha256=payload_hash(contract.model_dump(mode='json')),
        dataset_sha256=contract.source_artifact_sha256, dataset_fingerprint=contract.dataset_fingerprint,
        target=contract.target, task=contract.task, features=list(split.feature_columns), split_id=str(frozen.split_id),
        split_identity=frozen.split_identity, split_seed=frozen.split_seed, role_hashes=frozen.role_identity_hashes,
        training_seed=seed, max_rules=max_rules, normalization=split.normalization.mode.value,
        preprocessing_sha256=_preprocessing_sha(contract, split), model_spec_sha256=payload_hash(spec.to_dict()))
    return spec, binding


def _slots(backend):
    return {key: slot for key, slot in _allowlist(backend).items()
            if key.startswith('stages.0.blocks.0.block.variables.')
            and key.endswith(('.centers', '.raw_spreads'))}


def tensor_state(backend):
    tensors = dict(backend.state_dict())
    buffers = dict(backend.named_buffers())
    def encode(items):
        return {key: dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                          data=tensor.detach().cpu().contiguous().numpy().tobytes().hex())
                for key, tensor in items.items()}
    return {'tensors': encode(tensors), 'buffers': encode(buffers)}


def _restore(config, state):
    backend = deserialize_model_config(config, generator=torch.Generator())
    expected = backend.state_dict()
    if set(expected) != set(state['tensors']):
        raise ValueError('Неверный набор начальных тензоров.')
    for key, tensor in expected.items():
        saved = state['tensors'][key]
        raw = bytes.fromhex(saved['data'])
        if saved['shape'] != list(tensor.shape) or saved['dtype'] != str(tensor.dtype) or len(raw) != tensor.numel() * 4:
            raise ValueError('Неверная форма или тип начального тензора.')
        expected[key] = torch.frombuffer(bytearray(raw), dtype=tensor.dtype).reshape(tensor.shape)
        if not torch.isfinite(expected[key]).all():
            raise ValueError('Начальные параметры содержат неконечное число.')
    backend.load_state_dict(expected, strict=True)
    if tensor_state(backend) != state:
        raise ValueError('Начальное состояние и буферы не совпадают.')
    return backend


def _build(root, project_id, settings):
    adapter, contract, frozen, split, seed = _prepared(root, settings)
    spec, binding = _metadata(project_id, adapter, contract, frozen, split, seed, settings.max_rules)
    import ruanfis
    generator = torch.Generator().manual_seed(seed)
    model = FlatNeuroFuzzyModel(spec)
    with torch.no_grad():
        backend = build_bootstrapped_shallow_model(model._to_backend_config(ruanfis),
            torch.as_tensor(split.train_features, dtype=torch.float32),
            torch.as_tensor(split.train_targets, dtype=torch.float32),
            BootstrapOptions().to_backend(ruanfis, TaskType.REGRESSION), generator=generator)
    state = tensor_state(backend)
    return contract, split, backend, dict(identity=binding, spec=spec.to_dict(),
        config=serialize_model_config(backend), structure_sha256=_structure_hash(backend), baseline=state,
        shuffle_state=generator.get_state().numpy().tobytes().hex())


def _axis(normalization, index):
    mode = normalization.mode.value
    if mode == 'standard':
        return normalization.center[index], normalization.scale[index] or 1.
    if mode == 'minmax':
        low, high = normalization.minimum[index], normalization.maximum[index]
        return low, (high - low) or 1.
    return 0., 1.


def _original(value, offset, scale, center):
    result = value * scale + (offset if center else 0.)
    return result if math.isfinite(result) and math.isfinite(scale) and scale > 0 else None


def _cells(backend, split):
    connected = backend.stages[0].blocks[0]
    for key, slot in _slots(backend).items():
        variable = int(key.split('.variables.')[1].split('.')[0])
        column = int(connected.input_indices[variable])
        center = key.endswith('.centers')
        offset, scale = _axis(split.normalization, column)
        for index, term in enumerate(connected.block.variables[variable].term_names):
            effective = slot.effective()[index].item()
            yield dict(tensor_key=key, index=[index], feature=split.feature_columns[column], term=term,
                       parameter='center' if center else 'width', raw=_number(slot.raw[index].item()),
                       effective=_number(effective), original_units=_original(effective, offset, scale, center))


def catalog(root, project_id, settings):
    _, split, backend, base = _build(root, project_id, settings)
    binding = payload_hash(base)
    with _catalog_lock:
        _catalogs[binding] = base
        _catalogs.move_to_end(binding)
        if len(_catalogs) > _max_catalogs:
            _catalogs.popitem(last=False)
    return dict(binding=binding, normalization=settings.normalization, cells=list(_cells(backend, split)))


def draft_initialization(root, project_id, draft, *, save=False):
    if save:
        with _catalog_lock:
            return _apply_draft(root, project_id, draft, save=True)
    return _apply_draft(root, project_id, draft, save=False)


def _apply_draft(root, project_id, draft, *, save):
    adapter, contract, frozen, split, seed = _prepared(root, draft.settings)
    _, current = _metadata(project_id, adapter, contract, frozen, split, seed, draft.settings.max_rules)
    receipt_key = 'urn:ruflex:native-init:' + payload_hash(draft.model_dump(mode='json'))
    if save:
        store = _storage(root)
        # A blob already published before a lost reply is authoritative, including on reopen.
        for digest, (_, media_type, _) in store.index_snapshot().items():
            if media_type != MEDIA:
                continue
            record = ArtifactRecord.model_validate_json(store._record(digest).read_bytes())
            if record.source_uri == receipt_key:
                identity, _ = load_initialization(root, digest)
                if identity != current:
                    raise ExpertRequestConflict('Исходные данные или настройки изменились.')
                return initialization_receipt(root, project_id, digest)
    with _catalog_lock:
        base = _catalogs.get(draft.binding)
    if base is None or base['identity'] != current:
        raise ExpertRequestConflict('Черновик устарел или снят с хранения. Откройте начальные параметры заново.')
    backend = _restore(base['config'], base['baseline'])
    before = {} if save else {(cell['tensor_key'], tuple(cell['index'])): cell['original_units'] for cell in _cells(backend, split)}
    changes = apply_scalar_edits(backend, draft, slots=_slots(backend))
    changed_count = sum(row['changed'] for row in changes)
    if not save:
        after = {(cell['tensor_key'], tuple(cell['index'])): cell['original_units'] for cell in _cells(backend, split)}
        return dict(changes=[{**row,
            'original_before': before[row['tensor_key'], tuple(row['index'])],
            'original_after': after[row['tensor_key'], tuple(row['index'])]} for row in changes],
            changed_count=changed_count)
    if not changed_count:
        raise ValueError('Черновик не меняет начальные параметры.')
    _ensure_validation_policy_selection_open(root, contract.dataset_fingerprint)
    preprocessing = _persist_preprocessing_artifact(root, contract, split)
    if preprocessing != base['identity']['preprocessing_sha256']:
        raise ValueError('Идентификатор предобработки изменился.')
    from ruflex.domain.native_parameters import canonical_bytes
    payload = dict(format=FORMAT, base=base, binding=draft.binding,
                   edits=[e.model_dump(mode='json') for e in draft.edits], changes=changes, edited=tensor_state(backend))
    data = canonical_bytes(payload)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError('Артефакт начальных параметров слишком велик.')
    ref = _storage(root).ingest_bytes(data, metadata=ArtifactMetadata(
        media_type=MEDIA, source_kind='generated', producer=PRODUCER, source_uri=receipt_key,
        parent_artifacts=[contract.source_artifact_sha256, preprocessing]))
    return dict(sha256=ref.sha256, state_sha256=payload_hash(payload['edited']), binding=draft.binding,
                identity=base['identity'], changes=changes)


def load_initialization(root, digest):
    store = _storage(root)
    index = store.index_snapshot()
    record = _indexed_record(store, index, digest)
    if record.source_kind != 'generated' or record.media_type != MEDIA or record.producer != PRODUCER:
        raise ValueError('Неверное происхождение артефакта начальных параметров.')
    if record.size_bytes > 32 * 1024 * 1024:
        raise ValueError('Артефакт начальных параметров слишком велик.')
    with store.open(ArtifactRef(sha256=digest)) as stream:
        payload = json.load(stream)
    try:
        base = payload['base']
        identity = base['identity']
        if (payload['format'] != FORMAT or payload_hash(base) != payload['binding']
                or payload_hash(base['spec']) != identity['model_spec_sha256']
                or record.parent_artifacts != [identity['dataset_sha256'], identity['preprocessing_sha256']]):
            raise ValueError('Неверная привязка артефакта начальных параметров.')
        for parent in record.parent_artifacts:
            _indexed_record(store, index, parent)
        return identity, payload
    except (KeyError, TypeError) as error:
        raise ValueError('Некорректный артефакт начальных параметров.') from error


@dataclass
class VerifiedInitialization:
    spec: ShallowModelSpec
    backend: torch.nn.Module
    state_sha256: str
    generator: torch.Generator
    epoch_observer: Callable | None = None


def verify_initialization_for_fit(root, digest, project_id, adapter, contract, frozen, split, seed, parameters):
    identity, payload = load_initialization(root, digest)
    spec, expected = _metadata(project_id, adapter, contract, frozen, split, seed, parameters['max_rules'])
    if identity != expected:
        raise ExpertRequestConflict('Начальные параметры устарели для текущих данных или настроек.')
    return _verify_state(spec, payload)


def _verify_state(spec, payload):
    base = payload['base']
    try:
        backend = _restore(base['config'], base['baseline'])
        connected = backend.stages[0].blocks[0]
        if (len(backend.stages) != 1 or len(backend.stages[0].blocks) != 1
                or backend.input_dim != spec.input_dim or backend.decision_input_mode != 'final_only'
                or tuple(connected.input_indices.tolist()) != spec.feature_block.input_indices
                or tuple(v.name for v in connected.block.variables) != tuple(v.name for v in spec.feature_block.variables)
                or backend.decision_layer.output_dim != spec.decision_layer.output_dim
                or _structure_hash(backend) != base['structure_sha256']):
            raise ValueError('Структура начальной модели изменилась.')
        edits = [NativeScalarEdit.model_validate(edit) for edit in payload['edits']]
        changes = apply_scalar_edits(backend, SimpleNamespace(edits=edits), slots=_slots(backend))
        if (not any(row['changed'] for row in changes) or changes != payload['changes']
                or tensor_state(backend) != payload['edited']):
            raise ValueError('Начальные веса не совпадают с журналом правок.')
        generator = torch.Generator()
        generator.set_state(torch.frombuffer(bytearray.fromhex(base['shuffle_state']), dtype=torch.uint8))
        return VerifiedInitialization(spec, backend, payload_hash(payload['edited']), generator)
    except (KeyError, TypeError, RuntimeError, IndexError) as error:
        raise ValueError('Некорректное состояние начальной модели.') from error


def initialization_receipt(root, project_id, digest):
    identity, payload = load_initialization(root, digest)
    if identity['project_id'] != str(project_id):
        raise ValueError('Артефакт относится к другому проекту.')
    state = _verify_state(ShallowModelSpec.from_dict(payload['base']['spec']), payload)
    return dict(sha256=digest, state_sha256=state.state_sha256, identity=identity,
                binding=payload['binding'], changes=payload['changes'])


def check_saved_selection(root, project_id, request):
    identity, payload = load_initialization(root, request.initialization_artifact_sha256)
    adapter, contract, frozen, split, seed = _prepared(root, request)
    spec, expected = _metadata(project_id, adapter, contract, frozen, split, seed, request.max_rules)
    if identity != expected:
        raise ExpertRequestConflict('Начальные параметры устарели для текущих данных или настроек.')
    _ensure_validation_policy_selection_open(root, contract.dataset_fingerprint)
    _verify_state(spec, payload)


def verify_run_initialization(root, project_id, run):
    if not run.initialization_artifact_sha256:
        if run.initialization_state_sha256:
            raise ValueError('Missing initialization artifact binding.')
        return
    receipt = initialization_receipt(root, project_id, run.initialization_artifact_sha256)
    identity = receipt['identity']
    artifact = _storage(root)
    record = _indexed_record(artifact, artifact.index_snapshot(), run.model_artifact_sha256)
    if (receipt['state_sha256'] != run.initialization_state_sha256
            or identity['dataset_sha256'] != run.dataset_artifact_sha256
            or identity['preprocessing_sha256'] != run.preprocessing_artifact_sha256
            or identity['split_id'] != run.split.split_contract_id or identity['split_identity'] != run.split.split_identity
            or identity['training_seed'] != run.training_seed or identity['split_seed'] != run.split_seed
            or identity['features'] != run.feature_columns or identity['target'] != run.target
            or identity['task'] != run.task or identity['normalization'] != run.normalization.get('mode')
            or run.model_kind != KIND or run.adapter_key != ADAPTER
            or [run.dataset_artifact_sha256, run.preprocessing_artifact_sha256, run.initialization_artifact_sha256]
            != record.parent_artifacts):
        raise ValueError('TrainingRun does not match its frozen initialization.')


def saved_initializations(root, project_id, settings):
    adapter, contract, frozen, split, seed = _prepared(root, settings)
    _, expected = _metadata(project_id, adapter, contract, frozen, split, seed, settings.max_rules)
    store = _storage(root)
    receipts = []
    for digest, (_, media_type, _) in store.index_snapshot().items():
        if media_type == MEDIA:
            identity, _ = load_initialization(root, digest)
            if identity == expected:
                receipts.append(initialization_receipt(root, project_id, digest))
    return receipts
