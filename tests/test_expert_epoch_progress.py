"""Actual native training and durable expert epoch progress, not a stub trainer."""
import copy
import math
import shutil
from threading import Event
from uuid import UUID, uuid4

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from ruanfis.trainer import FuzzyTrainer, TrainingConfig
from ruflex.application.jobs import ExpertEpochProgress, ExpertTrainingProgress, Job, JobStatus, load_job, persist_job
from ruflex.application.strict_expert_rules import _load_empty_bounds_model, _load_model, _source
from test_expert_fine_tune_config import CONFIG, defaults
from test_expert_root_continuation import original, checked, tune, snapshot, assert_same_state
from test_expert_workflow import wait_for_job


@pytest.mark.parametrize('validation', [False, True])
@pytest.mark.parametrize('learning_rate', [0., .01])
def test_actual_trainer_observer_order_and_no_observer_identity(validation, learning_rate):
    torch.manual_seed(8)
    plain = nn.Linear(2, 1)
    observed = copy.deepcopy(plain)
    inputs = torch.rand(24, 2)
    targets = inputs[:, :1] * .6 + inputs[:, 1:] * .4
    args = (inputs[:16], targets[:16])
    if validation:
        args += (inputs[16:], targets[16:])
    # Fixed batch order makes the zero-LR plateau exact; nonzero LR still
    # exercises identical shuffled RNG trajectories.
    config = TrainingConfig(task_type='regression', max_epochs=8, learning_rate=learning_rate,
                            patience=2, batch_size=5, shuffle=learning_rate != 0.)
    rng = torch.random.get_rng_state()
    expected = FuzzyTrainer(plain, config).fit(*args)
    expected_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(rng)
    events, checkpoints = [], {}

    def observer(record, best_epoch):
        events.append((copy.deepcopy(record), best_epoch))
        assert record.epoch == len(events)
        assert math.isfinite(record.train_loss)
        assert (record.validation_loss is not None) == validation
        if validation:
            assert math.isfinite(record.validation_loss)
        if best_epoch == record.epoch:
            checkpoints[best_epoch] = copy.deepcopy(observed.state_dict())
        # A consumer cannot mutate the trainer's own history.
        record.train_metrics.clear()

    actual = FuzzyTrainer(observed, config).fit(*args, epoch_observer=observer)
    assert actual == expected
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    assert_same_state(plain.state_dict(), observed.state_dict())
    assert_same_state(checkpoints[actual.best_epoch], observed.state_dict())
    assert [r for r, _ in events] == list(actual.history)
    best, minimum = 0, math.inf
    for record, checkpoint in events:
        monitor = record.validation_loss if validation else record.train_loss
        if monitor < minimum:
            best, minimum = record.epoch, monitor
        assert checkpoint == best
    assert actual.best_epoch == best
    if learning_rate == 0.:
        assert actual.epochs_ran == 3 and best == 1


@pytest.mark.parametrize('selection', ['root', 'empty-child', 'bounds-child'])
def test_progress_during_actual_fit_and_readonly_recovery(original, monkeypatch, selection):
    client, root, session, run, url = original
    parent_id = None
    input_sha = run['model_artifact_sha256']
    if selection == 'empty-child':
        parent = tune(client, url)
    elif selection == 'bounds-child':
        parent = checked(client.post(url, json={'rules': [
            {'feature': 'x', 'operator': '>', 'threshold': .7, 'bound': 'lower', 'value': 1.}]}))
        parent = tune(client, url, parent['revision_id'])
    if selection != 'root':
        parent_id, input_sha = parent['revision_id'], parent['model_sha256']
        decoy = tune(client, url, parent_id)
        assert decoy['revision_id'] != parent_id
        assert decoy['model_sha256'] != input_sha
    frozen_run = _source(root, UUID(run['run_id']))
    loader = _load_model if selection == 'bounds-child' else _load_empty_bounds_model
    weights = loader(root, frozen_run, input_sha).backend_model.state_dict()
    entered, begin, first, finish = Event(), Event(), Event(), Event()
    real_fit = FuzzyTrainer.fit
    calls, observed, results = [], [], []

    def fit(self, *args, **kwargs):
        calls.append(self.config)
        assert_same_state(weights, self.model.state_dict())
        entered.set()
        assert begin.wait(10)
        observer = kwargs['epoch_observer']
        def wrapped(record, best_epoch):
            observed.append((record, best_epoch))
            observer(record, best_epoch)
            if record.epoch == 1:
                first.set()
                assert finish.wait(10)
        result = real_fit(self, *args, **{**kwargs, 'epoch_observer': wrapped})
        results.append(result)
        return result

    monkeypatch.setattr(FuzzyTrainer, 'fit', fit)
    # Tiny, positive LR is valid; actual float32 plateau triggers early stopping.
    config = {'learning_rate': 1e-30, 'batch_size': 7, 'patience': 1} if selection == 'root' else None
    epochs = 8 if config else 3
    payload = {'revision_id': parent_id, 'epochs': epochs, 'request_id': str(uuid4())}
    if config:
        payload['config'] = config
    identifier = UUID(payload['request_id'])
    effective = config or defaults(run)
    endpoint = f'{url}/jobs/{identifier}'
    before = snapshot(root)
    try:
        queued = checked(client.post(url + '/jobs', json=payload))
        assert queued['status'] == 'queued'
        assert queued['progress'] == 0
        assert queued['expert_training_progress'] == {
            'requested_epochs': epochs, 'completed_epochs': 0, 'best_epoch': 0,
            'effective_config': effective, 'history': [], 'summary': None}
        assert entered.wait(10)
        running = checked(client.get(endpoint), 200)
        assert running['status'] == 'running' and running['progress'] == 0
        assert running['expert_training_progress'] == queued['expert_training_progress']
        assert running['request'] == queued['request']
        begin.set()
        assert first.wait(10)
        live = checked(client.get(endpoint), 200)
        progress = live['expert_training_progress']
        assert live['status'] == 'running' and live['progress'] == 1 / epochs
        assert progress['completed_epochs'] == progress['best_epoch'] == 1
        record, best = observed[0]
        assert progress['history'] == [{'epoch': 1, 'train_loss': record.train_loss,
                                        'validation_loss': record.validation_loss, 'best_epoch': best}]
        assert progress['summary'] is None
        assert checked(client.post(url + '/jobs', json=payload)) == live
        assert client.post(url + '/jobs', json={**payload, 'epochs': epochs + 1}).status_code == 409
        assert load_job(root, identifier).model_dump(mode='json') == live
        assert len(calls) == 1 and not results
    finally:
        begin.set()
        finish.set()
    job = wait_for_job(client, url, identifier)
    assert job['status'] == 'succeeded', job
    assert job['progress'] == 1 and job['request'] == queued['request']
    actual = results[0]
    final = job['expert_training_progress']
    assert final['completed_epochs'] == actual.epochs_ran == len(observed)
    assert final['best_epoch'] == actual.best_epoch
    assert final['effective_config'] == effective
    assert final['history'] == [dict(epoch=r.epoch, train_loss=r.train_loss,
                                     validation_loss=r.validation_loss, best_epoch=b) for r, b in observed]
    if config:
        assert actual.epochs_ran < epochs
    assert calls[0].learning_rate == effective['learning_rate']
    assert calls[0].batch_size == effective['batch_size']
    assert calls[0].patience == effective['patience']
    child = next(r for r in checked(client.get(url), 200)['revisions'] if r['revision_id'] == job['output']['revision_id'])
    assert child['parent_revision_id'] == parent_id
    assert child['fine_tuning_summary'] == final['summary']
    assert final['summary']['validation_loss'] == actual.validation_loss
    for path, digest in before.items():
        if not path.startswith('jobs/') and path != 'artifacts/index.sqlite':
            assert snapshot(root)[path] == digest
    assert checked(client.post(url + '/jobs', json=payload)) == job
    assert len(calls) == 1
    # Simulate interruption after child publication but before the final Job receipt.
    receipt = load_job(root, identifier)
    receipt.status = JobStatus.RUNNING
    receipt.output = {}
    receipt.progress = actual.epochs_ran / epochs
    receipt.expert_training_progress = receipt.expert_training_progress.model_copy(update={'summary': None})
    persist_job(root, receipt)
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    opened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
    readonly = endpoint.replace(session, opened['session_id'])
    saved = snapshot(root)
    recovered = checked(client.get(readonly), 200)
    assert recovered['status'] == 'succeeded' and recovered['progress'] == 1
    assert recovered['output'] == job['output'] and recovered['expert_training_progress'] == final
    assert snapshot(root) == saved and len(calls) == 1
    assert client.post(readonly + '/cancel', json={}).status_code == 403


@pytest.mark.parametrize('failure', ['cancel', 'error'])
def test_progress_survives_cancel_error_and_retry(original, monkeypatch, failure):
    client, root, _, run, url = original
    first, release = Event(), Event()
    calls = []
    real_fit = FuzzyTrainer.fit
    def fit(self, *args, **kwargs):
        calls.append(1)
        observer = kwargs['epoch_observer']
        def wrapped(record, best):
            observer(record, best)
            if record.epoch == 1:
                first.set()
                assert release.wait(10)
                if failure == 'error':
                    raise RuntimeError('Injected failure after real completed epoch')
        return real_fit(self, *args, **{**kwargs, 'epoch_observer': wrapped})
    monkeypatch.setattr(FuzzyTrainer, 'fit', fit)
    payload = {'revision_id': None, 'epochs': 3, 'request_id': str(uuid4()), 'config': CONFIG}
    endpoint = f"{url}/jobs/{payload['request_id']}"
    try:
        queued = checked(client.post(url + '/jobs', json=payload))
        assert first.wait(10)
        live = checked(client.get(endpoint), 200)
        assert live['expert_training_progress']['completed_epochs'] == 1
        if failure == 'cancel':
            cancelled = checked(client.post(endpoint + '/cancel', json={}), 200)
            assert cancelled['status'] == 'running' and cancelled['request']['cancel_requested']
            assert cancelled['expert_training_progress'] == live['expert_training_progress']
        release.set()
    finally:
        release.set()
    terminal = wait_for_job(client, url, payload['request_id'])
    assert terminal['status'] == ('cancelled' if failure == 'cancel' else 'failed'), terminal
    assert not terminal['output']
    history = terminal['expert_training_progress']
    assert history['history'][0] == live['expert_training_progress']['history'][0]
    assert history['completed_epochs'] == (3 if failure == 'cancel' else 1)
    assert history['summary'] is None
    assert {k: v for k, v in terminal['request'].items() if k != 'cancel_requested'} == queued['request']
    before = snapshot(root)
    assert checked(client.post(url + '/jobs', json=payload)) == terminal
    assert checked(client.post(endpoint + '/resume', json={}), 200) == terminal
    assert snapshot(root) == before and calls == [1]
    assert checked(client.get(url), 200)['revisions'] == []


def test_progress_record_rejects_nonfinite_and_invalid_sequence():
    for loss in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValidationError):
            ExpertEpochProgress(epoch=1, train_loss=loss, validation_loss=1., best_epoch=1)
        with pytest.raises(ValidationError):
            ExpertEpochProgress(epoch=1, train_loss=1., validation_loss=loss, best_epoch=1)
    with pytest.raises(ValidationError):
        ExpertTrainingProgress(requested_epochs=1, effective_config=CONFIG, completed_epochs=2,
                               best_epoch=2, history=[dict(epoch=2, train_loss=1., validation_loss=1., best_epoch=2)])
    with pytest.raises(ValidationError):
        ExpertTrainingProgress(requested_epochs=2, effective_config=CONFIG, completed_epochs=1,
                               best_epoch=2, history=[dict(epoch=1, train_loss=1., validation_loss=1., best_epoch=2)])
    legacy = Job(kind='expert_fine_tune').model_dump(mode='json', exclude={'expert_training_progress'})
    assert Job.model_validate(legacy).expert_training_progress is None


@pytest.mark.parametrize('directory', ['artifacts/sha256', 'objects/artifacts'])
def test_readonly_inference_missing_artifact_directory_is_nonmutating(original, directory):
    client, root, session, run, url = original
    child = tune(client, url)
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    opened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
    readonly = url.replace(session, opened['session_id'])
    # Damage after successful read-only open; inference must not repair or create storage.
    shutil.rmtree(root / directory)
    before = {p.relative_to(root).as_posix() for p in root.rglob('*')}
    response = client.post(readonly + '/inference', json={'revision_id': child['revision_id'], 'inputs': {'x': .8, 'z': 1.}})
    assert response.status_code in (404, 422), response.text
    assert not (root / directory).exists()
    assert {p.relative_to(root).as_posix() for p in root.rglob('*')} == before
