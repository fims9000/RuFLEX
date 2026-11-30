"""Expert fine-tuning on the existing durable Job and local executor lifecycle."""
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid5

from ruflex.application.evidence_jobs import _new_job
from ruflex.application.execution import local_executor
from ruflex.application.jobs import Job, JobStatus, ExpertTrainingProgress, ExpertEpochProgress, load_job, persist_job, _job_path
from ruflex.application.strict_expert_rules import (
    _source, _revision, _save_revision, fine_tune_expert, _recover_fine_tune_revision,
    _effective_fine_tune_config, _root_fine_tune_binding, _preprocessing, _load_empty_bounds_model,
)
from ruflex.domain.strict_expert_rules import ExpertFineTuneConfig, ExpertModelRevision
from ruanfis.trainer import EpochRecord
from ruflex.application.training import _ensure_validation_policy_selection_open

_lock = RLock()
KIND = 'expert_fine_tune'


def _bound_job(root: Path, run_id: UUID, job_id: UUID) -> Job:
    job = load_job(root, job_id)
    if job.job_id != job_id or job.kind != KIND or job.request.get('run_id') != str(run_id):
        raise ValueError('Expert job does not belong to the selected training run.')
    return job


def _request_config(request: dict) -> ExpertFineTuneConfig | None:
    return ExpertFineTuneConfig.model_validate(request['config']) if 'config' in request else None


def _selected_revision(request: dict) -> UUID | None:
    # Missing selection is not equivalent to an explicit JSON null.
    if 'revision_id' not in request:
        raise ValueError('Expert job has no explicit model selection.')
    value = request['revision_id']
    if value is not None and not isinstance(value, str):
        raise ValueError('Expert job model selection must be a UUID string or null.')
    return UUID(value) if value is not None else None


def _verify_root_request(root: Path, run_id: UUID, request: dict) -> None:
    if _selected_revision(request) is None:
        if (_request_config(request) is None
                or request.get('root_binding') != _root_fine_tune_binding(_source(root, run_id))):
            raise ValueError('Root fine-tuning job does not match its frozen source and configuration.')


def _published_revision(root: Path, run_id: UUID, job: Job):
    """A reserved UUID alone is not evidence of the requested fine-tune."""
    _verify_root_request(root, run_id, job.request)
    identifier = uuid5(job.job_id, 'expert-revision')
    epochs = job.request.get('epochs')
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError('Published fine-tuning job has an invalid epoch request.')
    return _recover_fine_tune_revision(root, run_id, identifier,
                                       _selected_revision(job.request), epochs, _request_config(job.request))


def _check_progress_request(job: Job) -> ExpertTrainingProgress | None:
    progress = job.expert_training_progress
    if progress is not None and (
        progress.requested_epochs != job.request.get('epochs')
        or progress.effective_config != _request_config(job.request)
    ):
        raise ValueError('Epoch progress does not match the frozen job request.')
    return progress


def _complete_progress(job: Job, revision: ExpertModelRevision) -> None:
    progress = _check_progress_request(job)
    if progress is not None:
        if revision.fine_tuning_summary is None or (progress.summary is not None
                and progress.summary != revision.fine_tuning_summary):
            raise ValueError('Epoch progress summary does not match the published revision.')
        job.expert_training_progress = ExpertTrainingProgress.model_validate({
            **progress.model_dump(), 'summary': revision.fine_tuning_summary,
        })


def get_expert_job(root: Path, run_id: UUID, job_id: UUID) -> Job:
    with _lock:
        job = _bound_job(root, run_id, job_id)
        if job.status == JobStatus.SUCCEEDED:
            revision = _published_revision(root, run_id, job)
            if job.output.get('revision_id') != str(revision.revision_id):
                raise ValueError('Completed expert job output does not match its frozen request.')
            _complete_progress(job, revision)
        if job.status == JobStatus.RUNNING and not local_executor.is_active(project_root=root, job_id=job_id):
            try:
                revision = _published_revision(root, run_id, job)
                _complete_progress(job, revision)
                job.output = {'revision_id': str(revision.revision_id)}
                job.status = JobStatus.SUCCEEDED
                job.progress = 1.
            except (OSError, ValueError, RuntimeError):
                job.status = JobStatus.FAILED
                job.error = 'Worker interrupted before publication. No automatic retraining; start a new explicit job.'
            # A read-only status lookup derives recovery without modifying disk.
        else:
            _check_progress_request(job)
        return job


def start_expert_job(root: Path, run_id: UUID, revision_id: UUID | None, epochs: int, request_id: UUID, *,
                     config: ExpertFineTuneConfig | None = None) -> Job:
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError('Epoch count must be between 1 and 100.')
    legacy = {'run_id': str(run_id), 'revision_id': str(revision_id) if revision_id is not None else None, 'epochs': epochs}
    run = _source(root, run_id)
    effective = _effective_fine_tune_config(run, config)
    request = {**legacy, 'config': effective.model_dump(mode='json')}
    if revision_id is None:
        request['root_binding'] = _root_fine_tune_binding(run)
    with _lock:
        if _job_path(root, request_id).exists():
            job = _bound_job(root, run_id, request_id)
            saved = {key: value for key, value in job.request.items() if key != 'cancel_requested'}
            if saved != request and not (revision_id is not None and config is None and saved == legacy):
                from ruflex.application.expert_requests import ExpertRequestConflict
                raise ExpertRequestConflict('Job request ID has a different frozen payload.')
            return get_expert_job(root, run_id, request_id)
        if revision_id is not None:
            _revision(root, run, revision_id)
        else:
            _preprocessing(root, run)
            _load_empty_bounds_model(root, run, run.model_artifact_sha256)
        _ensure_validation_policy_selection_open(root, run.dataset_fingerprint)
        job = _new_job(KIND, job_id=request_id, request=request,
                       message='Queued: selected model weights and original TRAIN/VALIDATION.')
        job.expert_training_progress = ExpertTrainingProgress(requested_epochs=epochs, effective_config=effective)
        persist_job(root, job)
        local_executor.submit(project_root=root, job_id=job.job_id, operation=lambda: _execute(root, run_id, job.job_id))
        return job


def _execute(root: Path, run_id: UUID, job_id: UUID) -> None:
    with _lock:
        job = _bound_job(root, run_id, job_id)
        if job.status != JobStatus.QUEUED:
            return
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        job.message = 'Training; cancellation prevents publication at the next safe boundary.'
        persist_job(root, job)
    try:
        _verify_root_request(root, run_id, job.request)

        def observe(record: EpochRecord, best_epoch: int) -> None:
            with _lock:
                current = _bound_job(root, run_id, job_id)
                if current.status != JobStatus.RUNNING:
                    raise InterruptedError('Job is no longer running.')
                progress = _check_progress_request(current)
                if progress is None:
                    return  # legacy queued receipt
                entry = ExpertEpochProgress(epoch=record.epoch, train_loss=record.train_loss,
                                            validation_loss=record.validation_loss, best_epoch=best_epoch)
                current.expert_training_progress = ExpertTrainingProgress.model_validate({
                    **progress.model_dump(), 'history': (*progress.history, entry),
                    'completed_epochs': entry.epoch, 'best_epoch': best_epoch,
                })
                current.progress = entry.epoch / progress.requested_epochs
                persist_job(root, current)

        def publish(revision: ExpertModelRevision) -> ExpertModelRevision:
            with _lock:
                current = _bound_job(root, run_id, job_id)
                if current.status != JobStatus.RUNNING or current.request.get('cancel_requested'):
                    raise InterruptedError('Cancellation requested; no child revision was published.')
                _verify_root_request(root, run_id, current.request)
                _ensure_validation_policy_selection_open(root, _source(root, run_id).dataset_fingerprint)
                _complete_progress(current, revision)
                saved = _save_revision(root, revision)
                current.status = JobStatus.SUCCEEDED
                current.progress = 1.
                current.output = {'revision_id': str(saved.revision_id)}
                current.finished_at = datetime.now(timezone.utc)
                current.message = 'Child revision published with unchanged mandatory bounds (possibly empty).'
                persist_job(root, current)
                return saved
        fine_tune_expert(root, run_id, _selected_revision(job.request), job.request['epochs'],
                         output_id=uuid5(job_id, 'expert-revision'), config=_request_config(job.request),
                         expected_root_binding=job.request.get('root_binding'), publish=publish, epoch_observer=observe)
    except Exception as error:
        with _lock:
            current = _bound_job(root, run_id, job_id)
            if current.status != JobStatus.RUNNING:
                return  # Never overwrite a terminal state with a stale worker response.
            # Published revisions remain authoritative even if the final receipt failed.
            try:
                revision = _published_revision(root, run_id, current)
                _complete_progress(current, revision)
                current.status = JobStatus.SUCCEEDED
                current.output = {'revision_id': str(revision.revision_id)}
                current.progress = 1.
                current.finished_at = datetime.now(timezone.utc)
                persist_job(root, current)
            except (OSError, ValueError, RuntimeError):
                pass
            if current.status != JobStatus.SUCCEEDED:
                current.status = JobStatus.CANCELLED if isinstance(error, InterruptedError) else JobStatus.FAILED
                current.error = str(error)
                current.message = str(error)
                current.finished_at = datetime.now(timezone.utc)
                persist_job(root, current)


def cancel_expert_job(root: Path, run_id: UUID, job_id: UUID) -> Job:
    with _lock:
        job = _bound_job(root, run_id, job_id)
        if job.status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}:
            return job
        job.request['cancel_requested'] = True
        if job.status == JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.finished_at = datetime.now(timezone.utc)
        job.message = 'Cancellation requested. Native training may finish; publication is blocked.'
        return persist_job(root, job)


def resume_expert_job(root: Path, run_id: UUID, job_id: UUID) -> Job:
    with _lock:
        job = get_expert_job(root, run_id, job_id)
        if job.status != JobStatus.QUEUED:
            return job
        local_executor.resume(project_root=root, job_id=job_id, operation=lambda: _execute(root, run_id, job_id))
        return job
