"""Regression tests for the two Windows trial findings in M03.S02."""
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import sqlite3
from threading import Event
from uuid import UUID
import zipfile

import pytest
import torch

from ruflex.application import artifacts, native_parameter_preview
from ruflex.application.expert_package import verify_expert_package
from test_expert_root_continuation import original
from test_native_parameter_commit import commit, request
from test_native_parameter_preview import spec


def test_warm_start_publishes_while_native_read_is_restoring_tensors(original, monkeypatch):
    """Model a Windows sharing violation, with the reader paused inside restore."""
    from ruflex.application.strict_expert_rules import fine_tune_expert

    client, root, _, run, url = original
    child = commit(client, url, request(client, url))
    store = artifacts.ArtifactStore(root)
    restoring, resume = Event(), Event()
    open_index = set()
    real_connect, real_replace = sqlite3.connect, artifacts.os.replace
    real_restore = native_parameter_preview._load_empty_bounds_model

    class TrackingConnection(sqlite3.Connection):
        def close(self):
            super().close()
            open_index.discard(self)

    def connect(path, *args, **kwargs):
        if str(path).split('?')[0].endswith('/index.sqlite'):
            connection = real_connect(path, *args, factory=TrackingConnection, **kwargs)
            open_index.add(connection)
            return connection
        return real_connect(path, *args, **kwargs)

    def replace(src, dst):
        if dst == store.index_path and open_index:
            raise PermissionError(5, 'Simulated Windows sharing violation', str(dst))
        return real_replace(src, dst)

    def restore(*args, **kwargs):
        # Only the background API reader is paused, not the concurrent writer.
        if not restoring.is_set():
            restoring.set()
            assert resume.wait(10)
        return real_restore(*args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', connect)
    monkeypatch.setattr(artifacts.os, 'replace', replace)
    monkeypatch.setattr(native_parameter_preview, '_load_empty_bounds_model', restore)
    with ThreadPoolExecutor() as executor:
        reader = executor.submit(spec, client, url, child['revision_id'])
        try:
            assert restoring.wait(10)
            warm = fine_tune_expert(root, UUID(run['run_id']), UUID(child['revision_id']), 1)
            assert str(warm.parent_revision_id) == child['revision_id']
            assert warm.fine_tuning_summary.epochs_ran == 1
        finally:
            resume.set()
        assert reader.result(10)['binding']['parent_model_sha256'] == child['model_sha256']
    assert not open_index


@pytest.mark.parametrize('exponent', ['9' * 180, '-' + '9' * 179, '999'])
def test_malformed_decimal_audit_is_a_package_validation_error(original, monkeypatch, exponent):
    client, _, session, _, url = original
    child = commit(client, url, request(client, url))
    response = client.get(url + '/packages/' + child['revision_id'])
    assert response.status_code == 200
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    name = f"revisions/{child['revision_id']}.json"
    revision = json.loads(entries[name])
    revision['audit']['edits'][0]['value'] = '1e' + exponent
    entries[name] = json.dumps(revision).encode()
    manifest = json.loads(entries['manifest.json'])
    manifest['entries'][name] = {'sha256': sha256(entries[name]).hexdigest(), 'size_bytes': len(entries[name])}
    entries['manifest.json'] = json.dumps(manifest).encode()
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    malformed = buffer.getvalue()

    def forbidden(*args, **kwargs):
        pytest.fail('Static package verification attempted to load the uploaded model')

    monkeypatch.setattr(torch, 'load', forbidden)
    assert verify_expert_package(response.content)['valid']
    with pytest.raises(ValueError, match='scalar|decimal'):
        verify_expert_package(malformed)
    result = client.post(f'/api/projects/{session}/expert-rules/verify-package',
                         json={'zip_base64': base64.b64encode(malformed).decode()})
    assert result.status_code == 422


def test_index_snapshot_and_replace_hold_the_same_guard(original, monkeypatch):
    _, root, _, run, _ = original
    store = artifacts.ArtifactStore(root)
    real_connect, real_replace = sqlite3.connect, artifacts.os.replace
    observed = set()

    def probe_guard():
        acquired = artifacts._index_guard.acquire(blocking=False)
        if acquired:
            artifacts._index_guard.release()
        return acquired

    with ThreadPoolExecutor() as executor:
        class TrackingConnection(sqlite3.Connection):
            def close(self):
                assert not executor.submit(probe_guard).result(5)
                observed.add('sqlite-closed-under-guard')
                super().close()

        def connect(path, *args, **kwargs):
            if str(path).split('?')[0].endswith('/index.sqlite'):
                assert not executor.submit(probe_guard).result(5)
                return real_connect(path, *args, factory=TrackingConnection, **kwargs)
            return real_connect(path, *args, **kwargs)

        def replace(src, dst):
            if dst == store.index_path:
                assert not executor.submit(probe_guard).result(5)
                observed.add('replace-under-guard')
            return real_replace(src, dst)

        monkeypatch.setattr(sqlite3, 'connect', connect)
        monkeypatch.setattr(artifacts.os, 'replace', replace)
        # Acquiring the guard at the outer level also checks reentrancy.
        with artifacts._index_guard:
            assert run['model_artifact_sha256'] in store.index_snapshot()
        assert run['model_artifact_sha256'] in store.index_snapshot()
        store.rebuild_index()
    assert observed == {'sqlite-closed-under-guard', 'replace-under-guard'}
