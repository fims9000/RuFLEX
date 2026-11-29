"""Wire requests for native Gaussian initialization, independent of the training runtime."""
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ruflex.domain.native_parameters import Digest, NativeScalarEdit


class InitializationSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    split_contract_id: UUID
    split_seed: int = Field(ge=0, le=4294967295, strict=True)
    training_seed: int = Field(ge=0, le=4294967295, strict=True)
    normalization: str = Field(pattern='^(none|standard|minmax)$')
    max_rules: int = Field(ge=1, le=128, strict=True)


class InitializationDraft(BaseModel):
    model_config = ConfigDict(extra='forbid')
    settings: InitializationSettings
    binding: Digest
    edits: list[NativeScalarEdit] = Field(min_length=1, max_length=128)


class InitializedFit(InitializationSettings):
    request_id: UUID
    initialization_artifact_sha256: Digest
    max_epochs: int = Field(default=20, ge=1, le=2000)
    learning_rate: float = Field(default=0.01, gt=0., le=1.)
    batch_size: int = Field(default=32, ge=1, le=100000)
    patience: int | None = Field(default=8, ge=1, le=2000)
    rigor_profile: str = Field(default='CONFIRMATORY', pattern='^(EXPLORATORY|CONFIRMATORY|HIGH_ASSURANCE_LIKE)$')
