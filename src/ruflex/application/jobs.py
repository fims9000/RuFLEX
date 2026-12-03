from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
import json
import os
import tempfile
import time
from threading import RLock
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from ruflex.domain.strict_expert_rules import ExpertFineTuneConfig, ExpertFineTuningSummary
from ruflex._paths import replace_file

_job_io_lock = RLock()


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExpertEpochProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    epoch: int = Field(ge=1, le=100)
    train_loss: FiniteFloat
    validation_loss: FiniteFloat
    best_epoch: int = Field(ge=1, le=100)


class ExpertTrainingProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    requested_epochs: int = Field(ge=1, le=100)
    effective_config: ExpertFineTuneConfig
    completed_epochs: int = Field(default=0, ge=0, le=100)
    best_epoch: int = Field(default=0, ge=0, le=100)
    history: tuple[ExpertEpochProgress, ...] = Field(default=(), max_length=100)
    summary: ExpertFineTuningSummary | None = None

    @model_validator(mode="after")
    def validate_history(self):
        if self.completed_epochs != len(self.history) or self.completed_epochs > self.requested_epochs:
            raise ValueError("Invalid completed epoch count.")
        previous = 0
        for epoch, record in enumerate(self.history, 1):
            if record.epoch != epoch or record.best_epoch not in (previous, epoch):
                raise ValueError("Invalid epoch/checkpoint sequence.")
            previous = record.best_epoch
        if self.best_epoch != previous:
            raise ValueError("Best epoch differs from history.")
        if self.summary is not None and (self.summary.epochs_ran != self.completed_epochs
                or self.summary.best_epoch != self.best_epoch):
            raise ValueError("Summary differs from observed epochs.")
        return self


class Job(BaseModel):
    """Durable job record for non-training product operations and backend provenance."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    job_id: UUID = Field(default_factory=uuid4)
    kind: str
    status: JobStatus = JobStatus.QUEUED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    expert_training_progress: ExpertTrainingProgress | None = None
    message: str | None = None
    request: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    log: list[str] = Field(default_factory=list)
    execution_backend_key: str | None = None
    execution_backend_version: str | None = None
    execution_backend_provider: str | None = None


class JobStateError(ValueError):
    pass


# A short process-local transaction: close our own readers before replacing
# a job record; cancellation and the QUEUED -> RUNNING transition also share it.
job_transaction = _job_io_lock


def _jobs_root(project_root: Path) -> Path:
    root = Path(project_root).resolve() / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_path(project_root: Path, job_id: UUID) -> Path:
    return _jobs_root(project_root) / f"{job_id}.json"


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".job-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def persist_job(project_root: Path, job: Job) -> Job:
    with job_transaction:
        _atomic_write(_job_path(project_root, job.job_id), job.model_dump_json(indent=2))
    return job


def load_job(project_root: Path, job_id: UUID) -> Job:
    with job_transaction:
        job = Job.model_validate_json(_job_path(project_root, job_id).read_text(encoding="utf-8"))
        if job.job_id != job_id:
            raise JobStateError("Persisted job identity does not match the requested ID.")
        return job


def list_jobs(project_root: Path, *, kind: str | None = None) -> list[Job]:
    with job_transaction:
        jobs = [load_job(project_root, UUID(path.stem)) for path in _jobs_root(project_root).glob("*.json")]
    if kind is not None:
        jobs = [job for job in jobs if job.kind == kind]
    return sorted(jobs, key=lambda job: (job.created_at, str(job.job_id)), reverse=True)


def claim_queued_job(project_root: Path, job_id: UUID) -> Job | None:
    """Atomically claim queued work against cancellation in this local process."""
    with _job_io_lock:
        job = load_job(project_root, job_id)
        if job.status != JobStatus.QUEUED:
            return None
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        return persist_job(project_root, job)


def cancel_queued_job(project_root: Path, job_id: UUID) -> Job:
    """Cancel only before native work starts; never mislabel a completed artifact."""
    with job_transaction:
        job = load_job(project_root, job_id)
        if job.status == JobStatus.CANCELLED:
            return job
        if job.status != JobStatus.QUEUED:
            raise JobStateError(
                "This execution-backend job has already started and its native operation is not safely interruptible. "
                "Its persisted output will remain authoritative if it completes."
            )
        job.status = JobStatus.CANCELLED
        job.finished_at = datetime.now(timezone.utc)
        job.message = "Cancelled before the frozen execution backend started native work."
        job.log.append(job.message)
        return persist_job(project_root, job)
