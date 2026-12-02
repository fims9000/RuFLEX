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

from pydantic import BaseModel, ConfigDict, Field


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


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
job_transaction = RLock()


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
        # Windows readers outside this process may deny DELETE sharing. Keep
        # the previous JSON intact and retry only the relevant OS errors, for
        # at most 300 ms. A permanent refusal still propagates to the caller.
        for delay in (0.02, 0.04, 0.08, 0.16, None):
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                    raise
                time.sleep(delay)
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
