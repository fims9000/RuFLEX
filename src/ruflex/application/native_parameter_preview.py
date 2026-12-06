"""Read and preview scalar edits on a detached, verified native CPU checkpoint."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import sqlite3
import struct
from uuid import UUID

import torch

from ruanfis.memberships import GaussianMembership, SigmoidMembership
from ruflex._paths import filesystem_path
from ruflex.application.artifacts import ArtifactRecord, ArtifactRef, ArtifactStore
from ruflex.application.expert_requests import ExpertRequestConflict
from ruflex.application.native_rule_inspection import _canonical, _structure_hash
from ruflex.application.strict_expert_rules import (
    _check_parent, _load_empty_bounds_model, _native_weights, _preprocessing, _read_revision,
    _root, _source, _verify_fine_tune_artifact,
)
from ruflex.domain.native_parameters import NativeBinding, NativePreviewRequest


def _local(root: Path, path: Path) -> None:
    # Include intermediate directory links/junctions, not just the file itself.
    if path.resolve() != root.resolve() / path.relative_to(root):
        raise ValueError('Native evidence path is not canonical.')


def _indexed_record(store, index, digest):
    ref = ArtifactRef(sha256=digest)
    _local(store.root, store._blob(digest))
    _local(store.root, store._record(digest))
    result = store.verify(ref)
    if not result.valid:
        raise ValueError(result.message)
    record = ArtifactRecord.model_validate_json(store._record(digest).read_bytes())
    indexed = index.get(digest)
    if indexed != (record.size_bytes, record.media_type, record.source_kind):
        raise ValueError('Native evidence is missing or mismatched in the artifact index.')
    return record


def _check_frozen_axes(backend, spec):
    declared_blocks = ([spec['feature_block']] if 'feature_block' in spec else
                       [block for stage in spec['stages'] for block in stage['blocks']])
    actual_blocks = [connected.block for stage in backend.stages for connected in stage.blocks]
    layers = [(layer, declared, 'concept_names')
              for layer, declared in zip(actual_blocks, declared_blocks, strict=True)]
    layers.append((backend.decision_layer, spec['decision_layer'], 'output_names'))
    for layer, declared, labels in layers:
        if declared.get(labels) is not None and list(layer.output_names) != declared[labels]:
            raise ValueError('Имена координат не совпадают со спецификацией запуска.')
        for variable, expected in zip(layer.variables, declared['variables'], strict=True):
            membership = variable.membership
            m = expected['membership']
            matches = (isinstance(membership, GaussianMembership) and m['kind'] == 'gaussian'
                       and membership.min_spread == m['min_spread']) or (
                       isinstance(membership, SigmoidMembership) and m['kind'] == 'sigmoid'
                       and torch.equal(membership.working_range, torch.tensor(m['working_range'],
                                                                          dtype=membership.working_range.dtype)))
            if not matches or list(variable.term_names) != m['term_names']:
                raise ValueError('Параметры функции принадлежности не совпадают со спецификацией запуска.')


def _selection(root, run_id, revision_id):
    root = filesystem_path(root.resolve())
    for directory in ('runs', 'artifacts/sha256', 'objects/artifacts'):
        _local(root, root / directory)
        if not (root / directory).is_dir():
            raise FileNotFoundError('Missing native project storage.')
    _local(root, root / 'runs' / f'{run_id}.json')
    run = _source(root, run_id)
    store = ArtifactStore(root)
    _local(root, store.index_path)
    generator = torch.Generator(device='cpu')  # Restoring disposable modules must not advance training RNG.
    try:
        index = store.index_snapshot()
        _indexed_record(store, index, run.dataset_artifact_sha256)
        prep = _indexed_record(store, index, run.preprocessing_artifact_sha256)
        if (prep.source_kind != 'generated' or prep.parent_artifacts != [run.dataset_artifact_sha256]
                or prep.producer != {'component': 'ruflex.application.training', 'version': '1'}
                or prep.media_type != 'application/vnd.ruflex.preprocessing+json'):
            raise ValueError('Preprocessing artifact provenance mismatch.')
        _preprocessing(root, run)
        record = _indexed_record(store, index, run.model_artifact_sha256)
        flat = run.model_kind == 'flat_neuro_fuzzy'
        adapter = 'native_flat_neuro_fuzzy' if flat else 'native_deep_fuzzy_feature_learning'
        producers = [{'component': 'ruflex.runtime', 'adapter': f'model_adapter:ruflex.builtin:{adapter}:1'}]
        if flat:
            producers.insert(0, {'component': 'ruflex.application.training', 'version': '1'})
        if (record.source_kind != 'generated' or record.producer not in producers
                or record.media_type != 'application/x-pytorch-model'
                or record.parent_artifacts != [run.dataset_artifact_sha256, run.preprocessing_artifact_sha256]
                + ([run.initialization_artifact_sha256] if run.initialization_artifact_sha256 else [])):
            raise ValueError('Original model is not a generated native training artifact.')
        with store.open(ArtifactRef(sha256=record.sha256)) as stream:
            data = stream.read()
        if sha256(data).hexdigest() != record.sha256:
            raise ValueError('Original model bytes changed during inspection.')
        metadata = _native_weights(data).get('metadata')
        if flat:
            expected = dict(producer=record.producer['component'], model_kind=run.model_kind, task=run.task,
                            feature_columns=run.feature_columns, training_seed=run.training_seed if run.training_seed is not None else run.seed,
                            split_seed=run.split_seed if run.split_seed is not None else run.split.seed)
            if record.producer == producers[0]:
                expected.update(target=run.target, seed=run.seed)
        else:
            expected = dict(format='ruflex.deep-nf/v1', adapter_version='1', task=run.task,
                            feature_columns=run.feature_columns, **run.model_spec['fit_binding'])
        if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('Original checkpoint metadata differs from its training run.')
        original = _load_empty_bounds_model(root, run, record.sha256, generator=generator)
        backend = original.backend_model
        _check_frozen_axes(backend, original.spec.to_dict())
        root_structure = _structure_hash(backend)
        chain = []
        seen = set()
        rid = revision_id
        while rid is not None:
            if rid in seen:
                raise ValueError('Cyclic native parent chain.')
            seen.add(rid)
            _local(root, _root(root, run_id) / 'revisions' / f'{rid}.json')
            item = _read_revision(root, run, rid)
            _indexed_record(store, index, item.model_sha256)
            chain.append(item)
            rid = item.parent_revision_id
        parent = None
        for child in reversed(chain):
            _check_parent(run, child, parent)
            if child.schema_version == 3:
                from ruflex.application.native_parameter_commit import verify_edit
                backend = verify_edit(root, run, child, parent, backend, index)
            elif child.fine_tuning_epochs is not None:
                _verify_fine_tune_artifact(root, run, child, parent, generator=generator)
                backend = _load_empty_bounds_model(root, run, child.model_sha256, generator=generator).backend_model
                if _structure_hash(backend) != root_structure:
                    raise ValueError('Выбранная версия изменила структуру исходной модели.')
            parent = child
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError('Неполная или повреждённая спецификация native-модели.') from error
    except sqlite3.Error as error:
        raise ValueError('Native artifact index unavailable.') from error
    digest = parent.model_sha256 if parent else record.sha256
    bounds = [r.model_dump(mode='json') for r in parent.rules] if parent else []
    binding = NativeBinding(source_run_id=run_id, revision_id=revision_id, parent_model_sha256=digest,
                            structure_sha256=root_structure, preprocessing_sha256=run.preprocessing_artifact_sha256,
                            bounds_sha256=sha256(_canonical(bounds).encode()).hexdigest())
    return binding, bounds, backend, run.normalization['mode']


def _number(value: float) -> dict:
    if not math.isfinite(value):
        raise ValueError('Non-finite native parameter.')
    return {'decimal': str(Decimal.from_float(value)), 'bits': struct.pack('>f', value).hex()}


class InexactScalar(ValueError):
    def __init__(self, edit, nearest):
        super().__init__('Для этого значения требуется округление до float32.')
        self.suggestion = dict(value=edit.value, tensor_key=edit.tensor_key, index=edit.index, nearest=_number(nearest))


def _parse(edit):
    try:
        exact = Decimal(edit.value)
        rounded = struct.unpack('>f', struct.pack('>f', float(exact)))[0]
        if not math.isfinite(rounded):
            raise OverflowError
    except (OverflowError, ValueError, InvalidOperation) as error:
        raise ValueError('Значение вне диапазона float32.') from error
    if Decimal.from_float(rounded) == exact:
        return rounded
    # binary64 can round a decimal onto a binary32 midpoint. Compare adjacent binary32
    # magnitudes as exact rationals, using the even mantissa at a genuine tie.
    if exact.adjusted() >= -46:
        target = Fraction(exact.copy_abs())
        word = int.from_bytes(struct.pack('>f', abs(rounded)), 'big')
        def distance(n):
            value = struct.unpack('>f', n.to_bytes(4, 'big'))[0]
            return (abs(Fraction(value) - target), n % 2)
        chosen = min(range(max(0, word-1), min(0x7f7fffff, word+1)+1), key=distance)
        magnitude = struct.unpack('>f', chosen.to_bytes(4, 'big'))[0]
        rounded = -magnitude if exact.is_signed() else magnitude
    raise InexactScalar(edit, rounded)


@dataclass
class _Tensor:
    raw: torch.Tensor
    effective: Callable[[], torch.Tensor]
    transform: str
    axes: list[dict]
    coordinate_space: str


def _axis(kind, labels):
    return {'kind': kind, 'labels': list(labels)}


def _allowlist(backend):
    slots = {}
    decision = backend.decision_layer
    blocks = [(f'stages.{i}.blocks.{j}.block', connected.block,
               'model_inputs' if i == 0 else 'hidden_concepts')
              for i, stage in enumerate(backend.stages) for j, connected in enumerate(stage.blocks)]
    flat = len(backend.stages) == 1 and len(blocks) == 1 and backend.decision_input_mode == 'final_only'
    decision_space = 'hidden_concepts' if flat else 'decision_inputs'
    for prefix, layer, space in [*blocks, ('decision_layer', decision, decision_space)]:
        rule = _axis('rule', layer.rule_base.names)
        slots[prefix + '.rule_logits'] = _Tensor(layer.rule_logits, lambda l=layer: l.rule_probabilities,
                                                  'sigmoid', [rule], space)
        for i, variable in enumerate(layer.variables):
            m = variable.membership
            term = [_axis('term', [f'{variable.name} / {name}' for name in variable.term_names])]
            base = f'{prefix}.variables.{i}.membership.'
            slots[base+'centers'] = _Tensor(m.centers, lambda m=m: m.centers, 'identity', term, space)
            if isinstance(m, GaussianMembership):
                slots[base+'raw_spreads'] = _Tensor(m.raw_spreads, lambda m=m: m.spreads, 'softplus_min_spread', term, space)
            elif isinstance(m, SigmoidMembership):
                slots[base+'slopes'] = _Tensor(m.slopes, lambda m=m: m.slopes, 'identity', term, space)
            else:
                raise ValueError('Unsupported native membership family.')
    for prefix, layer, _ in blocks:
        slots[prefix+'.raw_consequents'] = _Tensor(layer.raw_consequents, lambda l=layer: l.consequents,
            'sigmoid', [_axis('rule', layer.rule_base.names), _axis('concept', layer.output_names)], 'hidden_concepts')
    inputs = _axis('concept' if flat else 'input', [variable.name for variable in decision.variables])
    outputs = _axis('output', decision.output_names)
    decision_rules = _axis('rule', decision.rule_base.names)
    slots['decision_layer.rule_weights'] = _Tensor(decision.rule_weights, lambda: decision.rule_weights, 'identity',
                                                  [decision_rules, inputs, outputs], decision_space)
    slots['decision_layer.rule_bias'] = _Tensor(decision.rule_bias, lambda: decision.rule_bias, 'identity',
                                               [decision_rules, outputs], decision_space)
    for slot in slots.values():
        if slot.raw.dtype != torch.float32 or list(slot.raw.shape) != [len(a['labels']) for a in slot.axes]:
            raise ValueError('Unsupported native tensor dtype or axes.')
    return slots


@torch.no_grad()
def parameter_spec(root: Path, run_id: UUID, revision_id: UUID | None):
    binding, bounds, backend, mode = _selection(root, run_id, revision_id)
    tensors = []
    for key, slot in _allowlist(backend).items():
        effective = slot.effective()
        values = [{'index': index, 'raw': _number(slot.raw[index].item()), 'effective': _number(effective[index].item())}
                  for index in product(*(range(n) for n in slot.raw.shape))]
        tensors.append(dict(key=key, shape=list(slot.raw.shape), dtype=str(slot.raw.dtype), axes=slot.axes,
                            transform=slot.transform, coordinate_space=slot.coordinate_space, values=values))
    return dict(schema_version=1, binding=binding, bounds=bounds, normalization_mode=mode, tensors=tensors)


@torch.no_grad()
def preview_parameters(root: Path, run_id: UUID, request: NativePreviewRequest):
    binding, bounds, backend, _ = _selection(root, run_id, request.binding.revision_id)
    if binding != request.binding:
        raise ExpertRequestConflict('Привязка черновика устарела. Загрузите выбранную версию заново.')
    changes = apply_scalar_edits(backend, request)
    return dict(preview_only=True, binding=binding, bounds=bounds, changes=changes,
                changed_count=sum(row['changed'] for row in changes))


@torch.no_grad()
def apply_scalar_edits(backend, request, *, slots=None):
    if slots is None:
        slots = _allowlist(backend)
    changes, seen = [], set()
    for edit in request.edits:
        index = tuple(edit.index)
        address = (edit.tensor_key, index)
        slot = slots.get(edit.tensor_key)
        if (not slot or len(index) != len(slot.raw.shape)
                or any(i >= size for i, size in zip(index, slot.raw.shape))):
            raise ValueError('Адрес отсутствует в спецификации параметров.')
        if address in seen:
            raise ValueError('Один адрес указан дважды.')
        seen.add(address)
        raw = _number(slot.raw[index].item())
        if raw['bits'] != edit.expected_before:
            raise ExpertRequestConflict('Исходные биты параметра изменились.')
        effective = _number(slot.effective()[index].item())
        slot.raw[index] = _parse(edit)
        after = _number(slot.raw[index].item())
        changes.append(dict(**edit.model_dump(), raw_before=raw, raw_after=after, changed=after['bits'] != raw['bits'],
                            effective_before=effective, effective_after=_number(slot.effective()[index].item())))
    return changes
