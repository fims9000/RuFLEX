"""Durable single-fit request for an immutable initialization artifact."""
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid5

from ruflex._paths import filesystem_path
from ruflex.application.datasets import load_dataset_contract, load_split_contract
from ruflex.application.evidence_jobs import _new_job
from ruflex.application.execution import local_executor
from ruflex.application.expert_requests import ExpertRequestConflict
from ruflex.application.jobs import JobStatus, _job_io_lock, claim_queued_job, load_job, persist_job
from ruflex.application.native_initialization import ADAPTER, KIND, check_saved_selection
from ruflex.application.runtime_training import train_with_adapter
from ruflex.application.training import _run_path, load_training_run, persist_training_run
from ruflex.runtime.registry import builtin_runtime_registry
from ruflex.domain.native_parameters import payload_hash

JOB_KIND = 'native_initialized_training'
_terminal = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
_running = set()


def _key(root, job_id):
    return filesystem_path(root.resolve()), job_id


def _run_id(job_id):
    return uuid5(job_id, JOB_KIND)


def get_job(root, project_id, job_id):
    with _job_io_lock:
        # load_job creates its directory. Check the exact path before a read-only GET.
        if not (filesystem_path(root.resolve()) / 'jobs' / f'{job_id}.json').is_file():
            raise FileNotFoundError('Запуск с начальными параметрами не найден.')
        job = load_job(root, job_id)
        if job.kind != JOB_KIND or job.request.get('project_id') != str(project_id):
            raise FileNotFoundError('Запуск с начальными параметрами не найден.')
        if job.status == JobStatus.RUNNING and _key(root, job_id) not in _running:
            run_id = _run_id(job_id)
            if _run_path(root, run_id).is_file():
                run = load_training_run(root, run_id)
                if run.initialization_artifact_sha256 == job.request['initialization_artifact_sha256']:
                    return job.model_copy(update={'status': JobStatus.SUCCEEDED, 'progress': 1.,
                                                   'output': {'run_id': str(run_id)}})
            return job.model_copy(update={'status': JobStatus.FAILED, 'error': 'Выполнение прервано. Начните отдельный запуск.'})
        return job


def reserve_fit(root, project_id, request):
    data = {'project_id': str(project_id), **request.model_dump(mode='json', exclude={'request_id'})}
    with _job_io_lock:
        try:
            existing = get_job(root, project_id, request.request_id)
        except FileNotFoundError:
            if (filesystem_path(root.resolve()) / 'jobs' / f'{request.request_id}.json').exists():
                raise ExpertRequestConflict('Этот идентификатор уже занят.')
        else:
            if existing.request != data:
                raise ExpertRequestConflict('Идентификатор уже связан с другими параметрами запуска.')
            return existing
        check_saved_selection(root, project_id, request)
        return persist_job(root, _new_job(JOB_KIND, job_id=request.request_id, request=data))


def submit_fit(root, project_id, job_id):
    local_executor.submit(project_root=root, job_id=job_id, operation=lambda: execute_fit(root, project_id, job_id))


def cancel_fit(root, project_id, job_id):
    with _job_io_lock:
        job = get_job(root, project_id, job_id)
        if job.status not in _terminal:
            job.status = JobStatus.CANCELLED
            job.finished_at = datetime.now(timezone.utc)
            persist_job(root, job)
        return job


def execute_fit(root, project_id, job_id):
    key = _key(root, job_id)
    with _job_io_lock:
        job = claim_queued_job(root, job_id)
        if job is None:
            return
        _running.add(key)
    try:
        started = perf_counter()
        request = job.request
        frozen_input = load_dataset_contract(root).model_dump(mode="json")
        registry = builtin_runtime_registry()
        frozen = load_split_contract(root, request['split_contract_id'])
        settings = {k: request[k] for k in ('normalization', 'max_rules', 'max_epochs', 'learning_rate',
                                            'batch_size', 'patience', 'rigor_profile')}
        parameters = dict(**settings, model_kind=KIND, adapter_key=ADAPTER,
            seed=request['training_seed'], split_seed=request['split_seed'], training_seed=request['training_seed'],
            split_contract_id=str(frozen.split_id), validation_fraction=frozen.validation_fraction,
            test_fraction=frozen.test_fraction, initialization_artifact_sha256=request['initialization_artifact_sha256'])
        adapter = registry.resolve_model_adapter(ADAPTER)
        declared = dict(schema_version=1, model_kind=KIND, adapter_key=ADAPTER,
                        adapter_version=adapter.descriptor.identity.version, parameters=parameters)

        def publish(run, registry):
            with _job_io_lock:
                current = load_job(root, job_id)
                if current.status == JobStatus.CANCELLED:
                    return
                _require_current_input(root, frozen_input, frozen)
                run.runtime_seconds = perf_counter() - started
                persist_training_run(root, run, registry=registry)
                current.status = JobStatus.SUCCEEDED
                current.output = {'run_id': str(run.run_id)}
                current.finished_at = datetime.now(timezone.utc)
                current.progress = 1.
                persist_job(root, current)

        def observe_epoch(record, best_epoch):
            if load_job(root, job_id).status == JobStatus.CANCELLED:
                raise InterruptedError('Обучение отменено после завершения эпохи.')

        train_with_adapter(root, registry=registry, adapter_key=ADAPTER, model_kind=KIND,
            split_seed=request['split_seed'], training_seed=request['training_seed'],
            validation_fraction=frozen.validation_fraction, test_fraction=frozen.test_fraction,
            parameters=parameters, split_contract_id=str(frozen.split_id), declared_training_config=declared,
            initialization_sha=request['initialization_artifact_sha256'], project_id=project_id,
            run_id=_run_id(job_id), publish=publish, epoch_observer=observe_epoch)
    except Exception as error:
        with _job_io_lock:
            current = load_job(root, job_id)
            if current.status == JobStatus.RUNNING and not _run_path(root, _run_id(job_id)).is_file():
                current.status = JobStatus.FAILED
                current.error = str(error)
                current.finished_at = datetime.now(timezone.utc)
                persist_job(root, current)
    finally:
        with _job_io_lock:
            _running.discard(key)


def _require_current_input(root, frozen_input, frozen_split):
    if (payload_hash(load_dataset_contract(root).model_dump(mode="json")) != payload_hash(frozen_input)
            or load_split_contract(root, frozen_split.split_id) != frozen_split):
        raise ExpertRequestConflict('Датасет или разбиение изменились во время обучения.')
