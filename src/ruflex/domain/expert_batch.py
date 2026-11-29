from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class ExpertBatch(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    schema_version: Literal[1] = 1
    batch_id: UUID = Field(default_factory=uuid4)
    source_run_id: UUID
    revision_id: UUID | None
    kind: Literal['csv', 'validation']
    model_sha256: str
    preprocessing_sha256: str
    rules_sha256: str
    inputs_sha256: str
    source_artifact_sha256: str | None = None
    split_identity: str | None = None
    inputs: list[dict[str, FiniteFloat]] = Field(min_length=1, max_length=10000)
    case_ids: list[str]
    base_predictions: list[FiniteFloat]
    final_predictions: list[FiniteFloat]
    matched_rule_ids: list[tuple[UUID, ...]]
    targets: list[FiniteFloat] | None = None
    base_metrics: dict[str, FiniteFloat] | None = None
    final_metrics: dict[str, FiniteFloat] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
