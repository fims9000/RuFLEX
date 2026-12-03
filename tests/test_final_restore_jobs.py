"""Small causal tests of the existing durable evidence-job lifecycle.
The simulated Windows error is distinct from the real Windows handle test.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import os
import time
from uuid import uuid4

import pytest
from ruflex.application import jobs, evidence_jobs
from ruflex.application.execution import local_executor


def denied():
    error = PermissionError(13, 'Access is denied (injected replacement refusal)')
    error.winerror = 5
    return error


def test_transient_replacement_and_permanent_refusal(tmp_path, monkeypatch):
    job = jobs.Job(kind='explanation_generation')
    jobs.persist_job(tmp_path, job)
    path = tmp_path / 'jobs' / f'{job.job_id}.json'
    old = path.read_bytes()
    replace = os.replace
    calls = []
    def transient(source, destination):
        calls.append(destination)
        assert path.read_bytes() == old
        if len(calls) == 1:
            raise denied()
        return replace(source, destination)
    monkeypatch.setattr(jobs.os, 'replace', transient)
    job.status = jobs.JobStatus.RUNNING
    jobs.persist_job(tmp_path, job)
    assert len(calls) == 2
    assert jobs.load_job(tmp_path, job.job_id).status == jobs.JobStatus.RUNNING
    last = path.read_bytes()
    calls.clear()
    def permanent(source, destination):
        calls.append(destination)
        raise denied()
    monkeypatch.setattr(jobs.os, 'replace', permanent)
    job.status = jobs.JobStatus.SUCCEEDED
    with pytest.raises(PermissionError):
        jobs.persist_job(tmp_path, job)
    assert 1 < len(calls) <= 6
    assert path.read_bytes() == last
    assert not list(path.parent.glob('.job-*'))
    print('Injected winerror=5: transient replacement succeeds, persistent denial preserves last JSON; attempts:', len(calls))


def test_concurrent_polling_and_atomic_json(tmp_path):
    job = jobs.Job(kind='explanation_generation')
    jobs.persist_job(tmp_path, job)
    entered = Event()
    def poll():
        entered.set()
        for _ in range(90):
            value = jobs.load_job(tmp_path, job.job_id)
            assert value.job_id == job.job_id
            assert jobs.list_jobs(tmp_path)[0].job_id == job.job_id
    with ThreadPoolExecutor(max_workers=2) as pool:
        reading = pool.submit(poll)
        assert entered.wait(5)
        for i in range(25):
            job.message = str(i)
            jobs.persist_job(tmp_path, job)
        reading.result(timeout=30)
    assert jobs.load_job(tmp_path, job.job_id).message == '24'


def test_inactive_job_not_reported_as_running(tmp_path):
    job = evidence_jobs._new_job('explanation_check', request={'explanation_id': str(uuid4()), 'validator_key': 'native_explanation_validator'})
    job.status = jobs.JobStatus.RUNNING
    jobs.persist_job(tmp_path, job)
    before = (tmp_path/'jobs'/f'{job.job_id}.json').read_bytes()
    view = evidence_jobs.get_evidence_job(tmp_path, job.job_id)
    assert view.status == jobs.JobStatus.FAILED
    assert 'OUTCOME_UNCERTAIN' in view.error
    assert (tmp_path/'jobs'/f'{job.job_id}.json').read_bytes() == before


def test_running_write_refusal_never_executes(tmp_path, monkeypatch):
    job = evidence_jobs._new_job('explanation_generation', request={})
    jobs.persist_job(tmp_path, job)
    persist = evidence_jobs.persist_job
    def fail_running(root, value):
        if value.status == jobs.JobStatus.RUNNING:
            raise denied()
        return persist(root, value)
    monkeypatch.setattr(evidence_jobs, 'persist_job', fail_running)
    monkeypatch.setattr(evidence_jobs, '_generate', lambda *_: pytest.fail('Operation executed without durable RUNNING'))
    evidence_jobs._execute(tmp_path, job.job_id)
    saved = jobs.load_job(tmp_path, job.job_id)
    assert saved.status == jobs.JobStatus.FAILED and saved.error
    assert not saved.output


@pytest.mark.skipif(os.name != 'nt', reason='Real Windows file-sharing semantics required')
def test_real_windows_handle_refuses_atomic_replace(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]; close.restype = wintypes.BOOL
    job = jobs.Job(kind='explanation_generation')
    jobs.persist_job(tmp_path, job)
    path = tmp_path/'jobs'/f'{job.job_id}.json'
    old = path.read_bytes()
    # A real reader sharing READ/WRITE but not DELETE forbids replacing its path.
    handle = create(str(path), 0x80000000, 0x1|0x2, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    replace = os.replace
    failures = []
    def observe(source, destination):
        nonlocal handle
        try:
            return replace(source, destination)
        except OSError as error:
            failures.append({'winerror':getattr(error,'winerror',None),'errno':error.errno,'stage':'replace','path':str(Path(destination).relative_to(tmp_path))})
            assert path.read_bytes() == old
            assert close(handle)
            handle = None
            raise
    monkeypatch.setattr(jobs.os, 'replace', observe)
    try:
        job.status = jobs.JobStatus.RUNNING
        jobs.persist_job(tmp_path, job)
        assert len(failures) == 1 and failures[0]['winerror'] in (5,32,33), failures
        assert jobs.load_job(tmp_path, job.job_id).status == jobs.JobStatus.RUNNING
        print('Actual Windows conflicting handle:', failures)
    finally:
        if handle is not None:
            close(handle)
