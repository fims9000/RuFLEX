"""A cross-family plan binds existing scientific objects, not a second fit protocol."""
from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Seed = Annotated[int, Field(ge=0, le=4294967295)]
ResearchModelKind = Literal["linear_regression", "decision_tree", "random_forest", "gradient_boosting", "flat_neuro_fuzzy", "mlp", "deep_fuzzy_feature_learning"]


class ResearchVariant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    model_kind: ResearchModelKind
    seeds: list[Seed] = Field(min_length=1, max_length=32)
    adapter_key: str | None = None
    adapter_version: str | None = None
    max_depth: int | None = Field(default=None, ge=1, le=1000)
    n_estimators: int = Field(default=100, ge=1, le=5000)
    learning_rate: float = Field(default=.01, gt=0, le=1)
    max_epochs: int = Field(default=20, ge=1, le=2000)
    batch_size: int = Field(default=32, ge=1, le=100000)
    patience: int = Field(default=8, ge=1, le=2000)
    hidden_units: int = Field(default=32, ge=2, le=512)
    max_rules: int = Field(default=8, ge=1, le=128)
    rule_generation_mode: Literal["prototype", "prototype_coverage"] = "prototype"
    membership_kind: Literal["gaussian", "sigmoid"] = "gaussian"

    hidden_stages: int = Field(default=2, ge=1, le=2)
    group_size: int = Field(default=2, ge=1, le=8)
    concepts_per_block: int = Field(default=2, ge=1, le=4)
    max_rule_arity: int = Field(default=2, ge=1, le=3)
    decision_input_mode: Literal["final_only", "all_stages", "raw_and_final", "raw_and_all_stages"] = "final_only"

    @model_validator(mode="after")
    def validate_seeds(self):
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Training seeds must be distinct within each variant.")
        if self.model_kind not in {"flat_neuro_fuzzy", "deep_fuzzy_feature_learning"} and self.rule_generation_mode != "prototype":
            raise ValueError("Feature coverage is an FNF option only.")
        if self.membership_kind != "gaussian" and self.model_kind != "flat_neuro_fuzzy":
            raise ValueError("Sigmoid membership is supported only by Flat NF.")
        return self

    def fit_parameters(self) -> dict:
        fields = {
            "linear_regression": (),
            "decision_tree": ("max_depth",),
            "random_forest": ("max_depth", "n_estimators"),
            "gradient_boosting": ("max_depth", "n_estimators", "learning_rate"),
            "flat_neuro_fuzzy": ("max_epochs", "learning_rate", "batch_size", "patience", "max_rules", "rule_generation_mode", "membership_kind"),
            "deep_fuzzy_feature_learning": ("max_epochs", "learning_rate", "batch_size", "patience", "max_rules", "rule_generation_mode", "hidden_stages", "group_size", "concepts_per_block", "max_rule_arity", "decision_input_mode"),
            "mlp": ("max_epochs", "learning_rate", "batch_size", "patience", "hidden_units"),
        }[self.model_kind]
        return {key: getattr(self, key) for key in fields}


class ResearchPlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    split_id: UUID
    normalization: Literal["standard", "none", "minmax"] = "standard"
    variants: list[ResearchVariant] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def validate_matrix(self):
        if len({v.name for v in self.variants}) != len(self.variants):
            raise ValueError("Use a distinct name for each variant, including FNF modes.")
        if sum(len(v.seeds) for v in self.variants) > 128:
            raise ValueError("A research plan supports up to 128 declared fits.")
        return self
