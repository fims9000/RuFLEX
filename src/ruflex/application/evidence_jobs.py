"""Persisted execution-backend orchestration for potentially expensive evidence work."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from uuid import UUID

from ruflex.application.jobs import Job, JobStatus, job_transaction, list_jobs, load_job, persist_job
from ruflex.runtime.backends import resolve_execution_backend


class EvidenceJobError(ValueError):
    pass


def _new_job(kind: str, *, execution_backend_key: str = "local_executor", **values) -> Job:
    from ruflex.runtime.errors import RuntimeErrorBase
    try:
        descriptor, _ = resolve_execution_backend(execution_backend_key)
    except RuntimeErrorBase as error:
        raise EvidenceJobError(f"Execution backend is unavailable: {error.code}: {error.message}") from error
    return Job(
        kind=kind,
        execution_backend_key=descriptor.identity.key,
        execution_backend_version=descriptor.identity.version,
        execution_backend_provider=descriptor.identity.provider,
        **values,
    )


def _submit(project_root: Path, job: Job) -> None:
    from ruflex.runtime.errors import RuntimeErrorBase
    try:
        descriptor, backend = resolve_execution_backend(job.execution_backend_key or "local_executor")
    except RuntimeErrorBase as error:
        raise EvidenceJobError(f"Persisted execution backend is unavailable: {error.code}: {error.message}") from error
    if (job.execution_backend_version, job.execution_backend_provider) != (descriptor.identity.version, descriptor.identity.provider):
        raise EvidenceJobError("Persisted job backend identity is incompatible with the active runtime.")
    if not backend.submit(project_root=project_root, job_id=job.job_id, operation=lambda: _execute(project_root, job.job_id)):
        raise EvidenceJobError("Execution backend did not accept the saved job.")


def _append(job: Job, message: str) -> None:
    job.message = message
    job.log.append(message)


def _generate(project_root: Path, request: dict) -> str:
    from ruflex.application.evidence import create_runtime_explanation
    run_id = UUID(request["run_id"])
    sample = {str(name): float(value) for name, value in request["sample"].items()}
    result = create_runtime_explanation(project_root, explainer_key=request["method"], run_id=run_id, sample=sample)
    return str(result.explanation_id)


_LOG = logging.getLogger(__name__)
_EVIDENCE_KINDS = {"explanation_generation", "explanation_check", "assurance_case", "verification_bundle_export"}


def _record_failure(project_root: Path, job: Job, error: Exception, *, uncertain: bool) -> None:
    job.status = JobStatus.FAILED
    job.finished_at = datetime.now(timezone.utc)
    job.error = ("JOB_OUTCOME_UNCERTAIN: " if uncertain else "") + str(error)
    _append(job, "Evidence operation did not confirm a successful durable result.")
    try:
        persist_job(project_root, job)
    except OSError:
        # Do not destroy the last valid record or invent a persisted FAILED
        # state when the disk is unavailable. GET projects an inactive job.
        _LOG.exception("Cannot record failure for job %s; last JSON retained", job.job_id)


def _execute(project_root: Path, job_id: UUID) -> None:
    job = None
    entered_operation = False
    try:
        with job_transaction:
            job = load_job(project_root, job_id)
            if job.status != JobStatus.QUEUED:
                return
            job.status = JobStatus.RUNNING
            job.started_at = datetime.now(timezone.utc)
            _append(job, "Frozen execution backend started persisted evidence operation.")
            persist_job(project_root, job)
        entered_operation = True
        if job.kind == "explanation_generation":
            output = {"explanation_id": _generate(project_root, job.request)}
        elif job.kind == "explanation_check":
            from ruflex.application.evidence import check_explanation
            result = check_explanation(project_root, UUID(job.request["explanation_id"]), validator_key=job.request["validator_key"])
            output = {"check_id": str(result.check_id)}
        elif job.kind == "assurance_case":
            from ruflex.application.assurance import create_assurance_case
            result = create_assurance_case(project_root)
            output = {"assurance_id": str(result.assurance_id)}
        elif job.kind == "verification_bundle_export":
            from ruflex.application.verification_bundle import export_verification_bundle
            result = export_verification_bundle(project_root)
            output = {key: str(value) for key, value in result.items()}
        else:
            raise EvidenceJobError(f"Unsupported evidence job kind {job.kind!r}.")
        job.output = output
        _verify_explanation_output(project_root, job)
        job.status = JobStatus.SUCCEEDED
        job.progress = 1.0
        job.finished_at = datetime.now(timezone.utc)
        _append(job, "Requested evidence operation persisted its canonical output.")
        persist_job(project_root, job)
    except Exception as error:
        _LOG.exception("Evidence job %s failed (entered_operation=%s)", job_id, entered_operation)
        if job is not None:
            # I/O can fail after a canonical object has been written. Never
            # auto-resubmit such a job, even if its final receipt is missing.
            _record_failure(project_root, job, error, uncertain=entered_operation and isinstance(error, OSError))


def _verify_explanation_output(project_root: Path, job: Job) -> None:
    from ruflex.application.evidence import load_explanation, load_explanation_check
    from ruflex.application.training import load_training_run, verify_training_model_artifact
    if job.kind == "explanation_generation":
        result = load_explanation(project_root, UUID(job.output["explanation_id"]))
        run = load_training_run(project_root, UUID(job.request["run_id"]))
        if (str(result.explanation_id) != job.output["explanation_id"] or result.run_id != run.run_id
                or result.model_artifact_sha256 != run.model_artifact_sha256
                or result.explainer_key != job.request["method"] or result.sample != job.request["sample"]
                or not verify_training_model_artifact(project_root, run)):
            raise EvidenceJobError("Persisted explanation does not match the frozen job request.")
    elif job.kind == "explanation_check":
        result = load_explanation_check(project_root, UUID(job.output["check_id"]))
        explanation = load_explanation(project_root, UUID(job.request["explanation_id"]))
        if (str(result.check_id) != job.output["check_id"] or result.explanation_id != explanation.explanation_id
                or result.run_id != explanation.run_id or result.validator_key != job.request["validator_key"]):
            raise EvidenceJobError("Persisted explanation check does not match the frozen job request.")


def _view(project_root: Path, job: Job) -> Job:
    if job.kind in _EVIDENCE_KINDS and job.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
        try:
            descriptor, backend = resolve_execution_backend(job.execution_backend_key or "local_executor")
            active = ((job.execution_backend_version, job.execution_backend_provider) == (descriptor.identity.version, descriptor.identity.provider)
                      and backend.is_active(project_root=project_root, job_id=job.job_id))
        except Exception:
            active = False
        if not active:
            # Read-only projection, not a fictional persisted transition.
            return job.model_copy(update={"status": JobStatus.FAILED, "error": "JOB_OUTCOME_UNCERTAIN: No active executor; inspect saved evidence before any new calculation.", "message": "Interrupted or unconfirmed job. Last durable record retained."})
    if job.kind in _EVIDENCE_KINDS and job.status == JobStatus.SUCCEEDED:
        _verify_explanation_output(project_root, job)
    return job


def get_evidence_job(project_root: Path, job_id: UUID) -> Job:
    with job_transaction:
        return _view(project_root, load_job(project_root, job_id))


def list_explanation_jobs(project_root: Path) -> list[Job]:
    with job_transaction:
        return [_view(project_root, job) for job in list_jobs(project_root)
                if job.kind in {"explanation_generation", "explanation_check"}]


def _launch(project_root: Path, job: Job) -> Job:
    with job_transaction:
        persist_job(project_root, job)
        try:
            _submit(project_root, job)
        except Exception as error:
            _record_failure(project_root, job, error, uncertain=False)
        return _view(project_root, load_job(project_root, job.job_id))


def start_explanation_generation_job(
    project_root: Path,
    *,
    run_id: UUID,
    sample: dict[str, float],
    method: str,
    execution_backend_key: str = "local_executor",
) -> Job:
    from ruflex.runtime import builtin_runtime_registry
    from ruflex.runtime.errors import RuntimeErrorBase
    try:
        builtin_runtime_registry().resolve_component("explainer", method)
    except RuntimeErrorBase as error:
        raise EvidenceJobError(f"Explanation runtime is unavailable: {error.code}: {error.message}") from error
    job = _new_job(
        kind="explanation_generation", execution_backend_key=execution_backend_key,
        request={"run_id": str(run_id), "sample": sample, "method": method},
        message="Queued for frozen execution backend.",
        log=["Request persisted before execution-backend submission."],
    )
    return _launch(project_root, job)


def start_explanation_check_job(project_root: Path, *, explanation_id: UUID, validator_key: str = "native_explanation_validator", execution_backend_key: str = "local_executor") -> Job:
    from ruflex.runtime import builtin_runtime_registry
    from ruflex.runtime.errors import RuntimeErrorBase
    try:
        builtin_runtime_registry().resolve_component("explanation_validator", validator_key)
    except RuntimeErrorBase as error:
        raise EvidenceJobError(f"Validator runtime is unavailable: {error.code}: {error.message}") from error
    job = _new_job(
        kind="explanation_check", execution_backend_key=execution_backend_key,
        request={"explanation_id": str(explanation_id), "validator_key": validator_key},
        message="Queued for frozen execution backend.",
        log=["Request persisted before execution-backend submission."],
    )
    return _launch(project_root, job)


def _start(project_root: Path, kind: str, *, execution_backend_key: str = "local_executor") -> Job:
    job = _new_job(
        kind,
        execution_backend_key=execution_backend_key,
        message="Queued for frozen execution backend.",
        log=["Request persisted before execution-backend submission."],
    )
    return _launch(project_root, job)


def start_assurance_case_job(project_root: Path, *, execution_backend_key: str = "local_executor") -> Job:
    return _start(project_root, "assurance_case", execution_backend_key=execution_backend_key)


def start_verification_bundle_export_job(project_root: Path, *, execution_backend_key: str = "local_executor") -> Job:
    return _start(project_root, "verification_bundle_export", execution_backend_key=execution_backend_key)
