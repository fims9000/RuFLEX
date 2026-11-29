from uuid import uuid4

import pytest
from pydantic import BaseModel

from ruflex.application.expert_requests import ExpertRequestConflict, execute_expert_request


class Result(BaseModel):
    value: str


def test_exact_request_is_not_executed_twice_and_changed_payload_conflicts(tmp_path):
    run, request = uuid4(), uuid4()
    calls = []
    def action(output):
        calls.append(output)
        return Result(value=str(output))
    first = execute_expert_request(tmp_path, run, request, 'save', {'x': .7}, Result, action)
    assert execute_expert_request(tmp_path, run, request, 'save', {'x': .7}, Result, action) == first
    assert len(calls) == 1
    with pytest.raises(ExpertRequestConflict, match='different'):
        execute_expert_request(tmp_path, run, request, 'save', {'x': .8}, Result, action)


def test_failed_native_operation_never_restarts_on_transport_retry(tmp_path):
    run, request = uuid4(), uuid4()
    calls = []
    def action(output):
        calls.append(output)
        raise RuntimeError('training interrupted')
    with pytest.raises(RuntimeError):
        execute_expert_request(tmp_path, run, request, 'fine-tune', {}, Result, action)
    with pytest.raises(ExpertRequestConflict, match='training interrupted'):
        execute_expert_request(tmp_path, run, request, 'fine-tune', {}, Result, action)
    assert len(calls) == 1


def test_overlapping_identical_request_cannot_execute_twice(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    run, request = uuid4(), uuid4()
    entered, release = Event(), Event()
    calls = []
    def action(output):
        calls.append(output)
        entered.set()
        assert release.wait(5)
        return Result(value=str(output))
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(execute_expert_request, tmp_path, run, request, 'save', {}, Result, action)
        try:
            assert entered.wait(5)
            with pytest.raises(ExpertRequestConflict, match='running'):
                execute_expert_request(tmp_path, run, request, 'save', {}, Result, action)
        finally:
            release.set()
        assert first.result().value == str(calls[0])
    assert len(calls) == 1
