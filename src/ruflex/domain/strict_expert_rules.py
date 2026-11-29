"""Versioned hard bounds on scalar regression predictions."""
from datetime import datetime, timezone
from math import inf, nextafter
from typing import Literal
from uuid import UUID, uuid4, uuid5

from ruflex.domain.native_parameters import NativeEditAudit, payload_hash

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_serializer, model_validator


class ExpertBound(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: UUID = Field(default_factory=uuid4)
    feature: str
    operator: Literal[">", ">=", "<", "<="]
    threshold: FiniteFloat
    bound: Literal["lower", "upper"]
    value: FiniteFloat

    def interval(self) -> tuple[float, float]:
        # JSON numeric inputs are finite binary64. Step by one representable
        # value for a strict endpoint so conflict checks match prediction.
        match self.operator:
            case ">":
                return nextafter(self.threshold, inf), inf
            case ">=":
                return self.threshold, inf
            case "<":
                return -inf, nextafter(self.threshold, -inf)
            case "<=":
                return -inf, self.threshold

    def matches(self, value: float) -> bool:
        start, end = self.interval()
        return start <= value <= end


def validate_bounds(rules: tuple[ExpertBound, ...], features: list[str]) -> None:
    ids: set[UUID] = set()
    for rule in rules:
        if rule.rule_id in ids:
            raise ValueError(f"Duplicate expert rule ID: {rule.rule_id}")
        ids.add(rule.rule_id)
        if rule.feature not in features:
            raise ValueError(f"Unknown model feature: {rule.feature}")
        start, end = rule.interval()
        if start == inf or end == -inf:
            raise ValueError(f"Rule {rule.rule_id} has no finite matching input.")

    # An empty output intersection always contains a conflicting lower/upper
    # pair. Predicates on distinct features can always hold simultaneously.
    for lower in (rule for rule in rules if rule.bound == "lower"):
        for upper in (rule for rule in rules if rule.bound == "upper"):
            if lower.value <= upper.value:
                continue
            if lower.feature == upper.feature:
                a, b = lower.interval()
                c, d = upper.interval()
                if max(a, c) > min(b, d):
                    continue
            raise ValueError(
                f"Conflicting expert rules: {lower.feature} {lower.operator} {lower.threshold} "
                f"requires prediction >= {lower.value}, while {upper.feature} {upper.operator} "
                f"{upper.threshold} requires prediction <= {upper.value}. "
                f"Rule IDs: {lower.rule_id} and {upper.rule_id}."
            )


class ExpertFineTuneConfig(BaseModel):
    """Effective settings for a new warm-start stage; epochs are stored separately."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    learning_rate: FiniteFloat = Field(strict=True, gt=0, le=1)
    batch_size: int = Field(strict=True, ge=1, le=100000)
    patience: int | None = Field(strict=True, ge=1, le=2000)


class ExpertFineTuningSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    epochs_ran: int = Field(ge=1, le=100)
    best_epoch: int = Field(ge=1, le=100)
    validation_loss: FiniteFloat
    learning_rate: FiniteFloat
    batch_size: int | None
    patience: int | None
    shuffle: Literal[False] = False
    device: Literal['cpu'] = 'cpu'

    @model_validator(mode='after')
    def valid_checkpoint(self):
        if self.best_epoch > self.epochs_ran:
            raise ValueError('Best epoch exceeds the completed epoch count.')
        return self


class ExpertModelRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2, 3] = 1
    kind: Literal["native_parameter_edit"] | None = None
    audit: NativeEditAudit | None = None
    revision_id: UUID = Field(default_factory=uuid4)
    parent_revision_id: UUID | None = None
    source_run_id: UUID
    source_model_sha256: str
    model_sha256: str
    preprocessing_sha256: str
    split_identity: str
    rules: tuple[ExpertBound, ...] = Field(max_length=100)
    fine_tuning_epochs: int | None = Field(default=None, ge=1, le=100)
    fine_tuning_summary: ExpertFineTuningSummary | None = None
    fine_tuning_config: ExpertFineTuneConfig | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


    @model_serializer(mode='wrap')
    def preserve_legacy_wire(self, handler):
        result = handler(self)
        if self.schema_version != 3:
            result.pop('kind', None)
            result.pop('audit', None)
        return result

    @model_validator(mode='before')
    @classmethod
    def strict_variant(cls, value):
        if isinstance(value, dict) and value.get('schema_version', 1) != 3 and ('kind' in value or 'audit' in value):
            raise ValueError('Native edit fields require revision schema 3.')
        return value

    @model_validator(mode="after")
    def revision_schema(self):
        if self.schema_version == 3:
            a = self.audit
            if (self.kind != 'native_parameter_edit' or a is None or self.fine_tuning_epochs is not None
                    or self.fine_tuning_config is not None or self.fine_tuning_summary is not None):
                raise ValueError('Schema 3 requires a native parameter edit audit without training.')
            if (self.revision_id != uuid5(a.request_id, 'native_parameter_edit') or a.binding.source_run_id != self.source_run_id
                    or a.binding.revision_id != self.parent_revision_id or a.split_identity != self.split_identity
                    or a.binding.preprocessing_sha256 != self.preprocessing_sha256
                    or a.binding.bounds_sha256 != payload_hash([r.model_dump(mode='json') for r in self.rules])
                    or self.model_sha256 == a.binding.parent_model_sha256):
                raise ValueError('Native edit audit does not match its revision.')
        if self.schema_version == 1 and not self.rules:
            raise ValueError("Schema 1 requires at least one mandatory bound.")
        if self.schema_version == 2 and (self.rules or self.fine_tuning_epochs is None
                or self.fine_tuning_config is None or self.fine_tuning_summary is None):
            raise ValueError("Schema 2 requires an empty-bound completed warm-start with effective configuration.")
        return self


class ExpertPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: UUID = Field(default_factory=uuid4)
    source_run_id: UUID
    revision_id: UUID | None
    model_sha256: str
    inputs: dict[str, FiniteFloat]
    base_prediction: FiniteFloat
    final_prediction: FiniteFloat
    matched_rule_ids: tuple[UUID, ...]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
