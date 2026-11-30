"""Transient, read-only comparison of two explicitly saved expert revisions."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, JsonValue

from ruflex.domain.strict_expert_rules import ExpertBound


class ComparisonModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class ComparedRevision(ComparisonModel):
    revision_id: UUID
    model_sha256: str
    preprocessing_sha256: str
    rules_sha256: str  # Native inspector layers, not mandatory bounds.
    structure_sha256: str
    mandatory_bounds_sha256: str


class ParameterMetadata(ComparisonModel):
    dtype: str
    shape: tuple[int, ...]


class NativeParameterChange(ComparisonModel):
    address: str
    before: JsonValue
    after: JsonValue
    metadata: ParameterMetadata


class ModifiedBound(ComparisonModel):
    rule_id: UUID
    before: ExpertBound
    after: ExpertBound


class MandatoryBoundsDiff(ComparisonModel):
    added: tuple[ExpertBound, ...]
    removed: tuple[ExpertBound, ...]
    modified: tuple[ModifiedBound, ...]


class ExpertRevisionComparison(ComparisonModel):
    schema_version: Literal[1] = 1
    source_run_id: UUID
    baseline: ComparedRevision
    candidate: ComparedRevision
    mandatory_bounds: MandatoryBoundsDiff
    native_changes: tuple[NativeParameterChange, ...]
    scope: str = 'Exact stored differences only; no quality or behavior improvement is inferred.'
