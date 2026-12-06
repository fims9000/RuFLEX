"""Transport expert dependencies as opaque bytes; never import or execute a model."""
import hashlib
import io
import json
from math import isfinite
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath
from uuid import UUID

from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.strict_expert_rules import _source, _revision, _preprocessing, _check_parent
from ruflex.domain.strict_expert_rules import ExpertModelRevision, validate_bounds
from ruflex.domain.training import TrainingRun

MAX_PACKAGE = 20 * 1024 * 1024
MAX_EXPANDED = 64 * 1024 * 1024


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Expert package JSON contains duplicate keys.')
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f'Expert package JSON contains non-finite constant {value}.')
    try:
        result = json.loads(data, object_pairs_hook=unique, parse_constant=constant)
        def depth(value, level=0):
            if level > 64:
                raise ValueError('Expert package JSON exceeds the nesting limit.')
            if isinstance(value, float) and not isfinite(value):
                raise ValueError('Expert package JSON contains a non-finite number.')
            if isinstance(value, dict):
                for child in value.values(): depth(child, level + 1)
            elif isinstance(value, list):
                for child in value: depth(child, level + 1)
        depth(result)
        return result
    except (RecursionError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError('Expert package JSON is invalid or too deeply nested.') from error


def export_expert_package(root: Path, run_id: UUID, revision_id: UUID) -> bytes:
    run = _source(root, run_id)
    _preprocessing(root, run)
    revision = _revision(root, run, revision_id)
    entries = {'run.json': run.model_dump_json(indent=2).encode()}
    digests = {run.model_artifact_sha256, run.preprocessing_artifact_sha256}
    current = revision
    while True:
        entries[f'revisions/{current.revision_id}.json'] = current.model_dump_json(indent=2).encode()
        digests.add(current.model_sha256)
        if current.parent_revision_id is None:
            break
        current = _revision(root, run, current.parent_revision_id)
    for digest in digests:
        with ArtifactStore(root).open(ArtifactRef(sha256=digest)) as stream:
            entries[f'blobs/{digest}'] = stream.read()
    if sum(map(len, entries.values())) > MAX_EXPANDED:
        raise ValueError('Expert package exceeds the 64 MiB expanded limit.')
    manifest = {
        'format': 'ruflex-expert-transport', 'schema_version': 1,
        'source_run_id': str(run_id), 'revision_id': str(revision_id),
        'training_data_included': False, 'fine_tuning_available': False,
        'model_policy': 'opaque bytes; verifier never deserializes model artifacts; no automatic import',
        'entries': {name: {'sha256': _sha(data), 'size_bytes': len(data)} for name, data in entries.items()},
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
        for name, data in entries.items():
            archive.writestr(name, data)
    result = output.getvalue()
    if len(result) > MAX_PACKAGE:
        raise ValueError('Expert package exceeds the 20 MiB ZIP limit.')
    verify_expert_package(result)
    return result


def verify_expert_package(data: bytes) -> dict:
    if len(data) > MAX_PACKAGE:
        raise ValueError('Expert package exceeds the 20 MiB ZIP limit.')
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if len(infos) > 1000 or len(names) != len(set(names)):
                raise ValueError('Expert package contains too many or duplicate entries.')
            if sum(item.file_size for item in infos) > MAX_EXPANDED:
                raise ValueError('Expert package exceeds the 64 MiB expanded limit.')
            for item in infos:
                path = PurePosixPath(item.filename)
                if (path.is_absolute() or '..' in path.parts or '\\' in item.filename or ':' in item.filename
                    or item.is_dir() or stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1
                    or item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                    raise ValueError('Expert package contains an unsafe path, link or encrypted entry.')
                if item.filename != 'manifest.json' and item.filename != 'run.json' and not re.fullmatch(
                        r'(revisions/[0-9a-f-]{36}\.json|blobs/[0-9a-f]{64})', item.filename):
                    raise ValueError('Expert package contains an unsupported entry.')
            if 'manifest.json' not in names or archive.getinfo('manifest.json').file_size > 256 * 1024:
                raise ValueError('Expert package manifest is missing or too large.')
            manifest = _json(archive.read('manifest.json'))
            if not isinstance(manifest, dict):
                raise ValueError('Expert package manifest must be a JSON object.')
            if (manifest.get('format') != 'ruflex-expert-transport' or manifest.get('schema_version') != 1
                or manifest.get('training_data_included') is not False or manifest.get('fine_tuning_available') is not False):
                raise ValueError('Expert package format or data capability is invalid.')
            expected = manifest['entries']
            if not isinstance(expected, dict) or set(names) != {'manifest.json', *expected}:
                raise ValueError('Expert package entries do not match its manifest.')
            payloads = {}
            expanded = 0
            for name, record in expected.items():
                with archive.open(name) as stream:
                    content = stream.read(MAX_EXPANDED - expanded + 1)
                expanded += len(content)
                if expanded > MAX_EXPANDED:
                    raise ValueError('Expert package actual expanded size exceeds 64 MiB.')
                if len(content) != record['size_bytes'] or _sha(content) != record['sha256']:
                    raise ValueError('Expert package checksum or size mismatch.')
                if name.startswith('blobs/') and name != 'blobs/' + _sha(content):
                    raise ValueError('Expert package blob identity is invalid.')
                payloads[name] = content
    except (zipfile.BadZipFile, KeyError, TypeError, UnicodeError, json.JSONDecodeError, RuntimeError) as error:
        raise ValueError(f'Invalid expert transport package: {error}') from error
    if 'run.json' not in payloads:
        raise ValueError('Expert package source run is missing.')
    run = TrainingRun.model_validate(_json(payloads['run.json']))
    if (str(run.run_id) != manifest['source_run_id'] or run.task != 'regression'
            or run.model_kind not in {'flat_neuro_fuzzy', 'deep_fuzzy_feature_learning'}):
        raise ValueError('Expert package source run identity or capability is invalid.')
    revisions = {}
    for name, content in payloads.items():
        if name.startswith('revisions/'):
            revision = ExpertModelRevision.model_validate(_json(content))
            if (name != f'revisions/{revision.revision_id}.json' or revision.source_run_id != run.run_id
                or revision.source_model_sha256 != run.model_artifact_sha256
                or revision.preprocessing_sha256 != run.preprocessing_artifact_sha256
                or revision.split_identity != run.split.split_identity):
                raise ValueError('Expert package revision provenance is invalid.')
            validate_bounds(revision.rules, run.feature_columns)
            revisions[revision.revision_id] = revision
    selected = UUID(manifest['revision_id'])
    required = {run.model_artifact_sha256, run.preprocessing_artifact_sha256}
    visited = set()
    current_id = selected
    while current_id is not None:
        if current_id in visited or current_id not in revisions:
            raise ValueError('Expert package parent chain is cyclic or incomplete.')
        visited.add(current_id)
        revision = revisions[current_id]
        _check_parent(run, revision, revisions.get(revision.parent_revision_id))
        if revision.schema_version == 3:
            from ruflex.application.native_edit_checkpoint import native_edit_bytes
            before = payloads.get('blobs/' + revision.audit.binding.parent_model_sha256)
            after = payloads.get('blobs/' + revision.model_sha256)
            if before is None or after is None or native_edit_bytes(before, run.model_spec, revision.audit) != after:
                raise ValueError('Packaged native edit differs from the declared scalar changes.')
        required.add(revision.model_sha256)
        current_id = revision.parent_revision_id
    if visited != set(revisions) or {name for name in payloads if name.startswith('blobs/')} != {f'blobs/{digest}' for digest in required}:
        raise ValueError('Expert package has missing or unrelated revision/model dependencies.')
    preprocessing = _json(payloads[f'blobs/{run.preprocessing_artifact_sha256}'])
    if (preprocessing.get('normalization') != run.normalization or preprocessing.get('feature_columns') != run.feature_columns
        or preprocessing.get('dataset_fingerprint') != run.dataset_fingerprint
        or preprocessing.get('dataset_artifact_sha256') != run.dataset_artifact_sha256):
        raise ValueError('Expert package preprocessing does not match the source run.')
    from ruflex.application.native_edit_checkpoint import OVERLAY_PRODUCER
    has_overlay = any(revision.audit and revision.audit.producer == OVERLAY_PRODUCER for revision in revisions.values())
    scope = 'Transport checksums and declarative provenance only. '
    if has_overlay:
        scope += 'Native overlays are checked as canonical declarations; their tensor replay requires the verified local parent. '
    return {'valid': True, 'integrity_verified': True, 'authenticity_verified': False,
            'sha256': _sha(data), 'source_run_id': str(run.run_id),
            'revision_id': str(selected), 'revisions': len(revisions), 'artifacts': len(required),
            'training_data_included': False, 'fine_tuning_available': False,
            'scope': scope + 'Model bytes were not executed; no import is provided.'}
