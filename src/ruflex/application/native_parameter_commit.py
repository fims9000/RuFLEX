"""Publish or recover one immutable native scalar edit under an exact request ID."""
from contextlib import closing
from hashlib import sha256
import sqlite3

import torch

from ruflex._paths import display_path, filesystem_path
from ruflex.application.artifacts import ArtifactMetadata, ArtifactRef, ArtifactStore
from ruflex.application.expert_requests import ExpertRequestConflict, _database, execute_expert_request
from ruflex.application.native_edit_checkpoint import edited_checkpoint
from ruflex.application.native_parameter_preview import _indexed_record, _local, _selection, apply_scalar_edits
from ruflex.application.native_rule_inspection import _structure_hash
from ruflex.application.strict_expert_rules import _check_parent, _load_empty_bounds_model, _root, _save_revision, _source
from ruflex.application.training import _ensure_validation_policy_selection_open
from ruflex.domain.native_parameters import NativeEditAudit, NativePreviewRequest, payload_hash
from ruflex.domain.strict_expert_rules import ExpertModelRevision

PRODUCER = {'component': 'ruflex.studio.native_parameter_edit', 'version': '1'}


def _metadata(audit):
    return ArtifactMetadata(media_type='application/x-pytorch-model', source_kind='generated',
                            original_name='native-parameter-edit.pt', producer=PRODUCER,
                            parent_artifacts=[audit.binding.parent_model_sha256, audit.binding.preprocessing_sha256])


def _saved_rows(backend, draft):
    return [{key: row[key] for key in ('tensor_key','index','expected_before','value')} |
            {'raw_before': row['raw_before']['decimal'], 'raw_after': row['raw_after']['decimal'],
             'after_bits': row['raw_after']['bits']} for row in apply_scalar_edits(backend, draft)]


def _check_state(expected, actual):
    if _structure_hash(expected) != _structure_hash(actual):
        raise ValueError('Native edit changed the model structure.')
    for left, right in ((dict(expected.named_parameters()), dict(actual.named_parameters())),
                        (dict(expected.named_buffers()), dict(actual.named_buffers()))):
        if left.keys() != right.keys():
            raise ValueError('Native edit changed the named tensor set.')
        for key, tensor in left.items():
            other = right[key]
            if (tensor.shape != other.shape or tensor.dtype != other.dtype or not torch.equal(
                    tensor.detach().contiguous().view(torch.uint8), other.detach().contiguous().view(torch.uint8))):
                raise ValueError(f'Undeclared tensor change: {key}')


def _receipt(root, rev):
    path = _database(root)
    _local(ArtifactStore(root).root, path)
    try:
        with closing(sqlite3.connect(display_path(path).as_uri() + '?mode=ro', uri=True)) as db:
            row = db.execute('SELECT run_id,operation,payload_hash,output_id,result_json FROM requests WHERE request_id=?',
                             (str(rev.audit.request_id),)).fetchone()
    except sqlite3.Error as exc:
        raise ValueError('Native edit receipt is unavailable.') from exc
    if not row or row[:4] != (str(rev.source_run_id),'native_parameter_edit',rev.audit.payload_sha256,str(rev.revision_id)):
        raise ValueError('Native edit is missing its bound request receipt.')
    if row[4] is not None and ExpertModelRevision.model_validate_json(row[4]) != rev:
        raise ValueError('Native edit differs from its completed receipt.')


def verify_edit(root, run, revision, parent, backend, index):
    """Parent is already verified, root first. No model from a foreign record is opened."""
    audit = revision.audit
    _check_parent(run, revision, parent)
    _receipt(root, revision)
    store = ArtifactStore(root)
    record = _indexed_record(store, index, revision.model_sha256)
    expected = _metadata(audit)
    if any(getattr(record, k) != v for k,v in expected.model_dump().items()):
        raise ValueError('Native edit artifact producer or parents mismatch.')
    if (_structure_hash(backend) != audit.binding.structure_sha256
            or _saved_rows(backend, audit.draft()) != [e.model_dump() for e in audit.edits]):
        raise ValueError('Native edit audit differs from its frozen parent.')
    with store.open(ArtifactRef(sha256=audit.binding.parent_model_sha256)) as src:
        rebuilt = edited_checkpoint(src.read(), run.model_spec, audit)
    if sha256(rebuilt).hexdigest() != revision.model_sha256:
        raise ValueError('Native edit blob is not the exact declared tensor patch.')
    actual = _load_empty_bounds_model(root, run, revision.model_sha256, generator=torch.Generator()).backend_model
    _check_state(backend, actual)
    return actual


def commit_parameters(root, run_id, request):
    from uuid import uuid5
    root = filesystem_path(root.resolve())
    _local(root, _database(root))
    output_id = uuid5(request.request_id, 'native_parameter_edit')
    _local(root, _root(root, run_id) / 'revisions' / f'{output_id}.json')
    draft = NativePreviewRequest(binding=request.binding, edits=request.edits)
    payload = draft.model_dump(mode='json')

    def publish(output):
        run = _source(root, run_id)
        _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
        binding, bounds, backend, _ = _selection(root, run_id, draft.binding.revision_id)
        if binding != draft.binding:
            raise ExpertRequestConflict('Привязка черновика устарела.')
        rows = _saved_rows(backend, draft)
        audit = NativeEditAudit(request_id=request.request_id, producer='ruflex.studio.native_parameter_edit/v1',
            binding=binding, split_identity=run.split.split_identity, payload_sha256=payload_hash(payload), edits=rows)
        store = ArtifactStore(root)
        with store.open(ArtifactRef(sha256=binding.parent_model_sha256)) as src:
            data = edited_checkpoint(src.read(), run.model_spec, audit)
        candidate = sha256(data).hexdigest()
        _local(root, store._blob(candidate))
        _local(root, store._record(candidate))
        artifact = store.ingest_bytes(data, metadata=_metadata(audit))
        actual = _load_empty_bounds_model(root, run, artifact.sha256, generator=torch.Generator()).backend_model
        _check_state(backend, actual)
        rev = ExpertModelRevision(schema_version=3, kind='native_parameter_edit', audit=audit, revision_id=output,
            parent_revision_id=binding.revision_id, source_run_id=run_id, source_model_sha256=run.model_artifact_sha256,
            preprocessing_sha256=binding.preprocessing_sha256, model_sha256=artifact.sha256, rules=bounds,
            split_identity=run.split.split_identity)
        # Re-read the selected parent and the durable model record before exposing the revision filename.
        current, _, _, _ = _selection(root, run_id, binding.revision_id)
        if current != binding:
            raise ExpertRequestConflict('Выбранная версия изменилась перед сохранением.')
        _local(root, store.index_path)
        record = _indexed_record(store, store.index_snapshot(), artifact.sha256)
        if any(getattr(record,k) != v for k,v in _metadata(audit).model_dump().items()):
            raise ValueError('Native edit artifact record mismatch before publication.')
        _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
        return _save_revision(root, rev)

    def recover(output):
        from ruflex.application.strict_expert_rules import _revision
        revision = _revision(root, _source(root,run_id), output)
        if revision.kind != 'native_parameter_edit' or revision.audit.draft() != draft or revision.audit.request_id != request.request_id:
            raise ExpertRequestConflict('Опубликованная версия не соответствует запросу.')
        return revision

    return execute_expert_request(root, run_id, request.request_id, 'native_parameter_edit',
                                  payload, ExpertModelRevision, publish, recover_native=recover)
