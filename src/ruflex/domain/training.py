from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EpochPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epoch: int
    train_loss: float
    validation_loss: float | None = None
    train_metrics: dict[str, float] = Field(default_factory=dict)
    validation_metrics: dict[str, float] | None = None


class SplitProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Legacy runs have random_holdout. New runs bind an application-owned
    # SplitContract family and exact role membership before model fitting.
    family: str = "random_holdout"
    # `seed` is retained for RC2.1 project compatibility.  New objects record
    # the seed that controls membership explicitly as `split_seed`.
    seed: int
    split_seed: int | None = None
    split_identity: str | None = None
    split_contract_id: str | None = None
    group_column: str | None = None
    time_column: str | None = None
    site_column: str | None = None
    role_identity_hashes: dict[str, str] = Field(default_factory=dict)
    validation_fraction: float
    test_fraction: float
    train_count: int
    validation_count: int
    test_count: int
    preprocessing_fit_scope: Literal["train_only"] = "train_only"
    test_status: Literal["LOCKED_NOT_EVALUATED"] = "LOCKED_NOT_EVALUATED"

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_seed(cls, value: object) -> object:
        if isinstance(value, dict) and value.get("split_seed") is None and value.get("seed") is not None:
            value = dict(value)
            value["split_seed"] = value["seed"]
        return value


class PredictionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row: int
    source_row: int | None = None
    # New evidence carries a dataset-bound identity.  Legacy records remain
    # readable through source_row but are explicitly less strong provenance.
    row_identity: str | None = None
    target: float
    prediction: float
    probability: float | None = None
    calibrated_probability: float | None = None
    predicted_label: int | None = None
    residual: float | None = None


class ConfusionMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


class CalibrationBin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lower: float
    upper: float
    count: int
    mean_probability: float
    observed_positive_rate: float


class OperatingCurvePoint(BaseModel):
    """One persisted point on a binary-classification operating curve."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class TrainingRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # v3 binds new fits to an immutable runtime adapter identity.  All fields
    # are optional on read so v1/v2 project evidence remains inspectable.
    schema_version: int = 3
    run_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["succeeded"] = "succeeded"
    # Adapter-owned concrete kinds are open strings.  Validation is performed
    # by the persisted runtime binding, not an obsolete closed union.
    model_kind: str = "flat_neuro_fuzzy"
    task: Literal["regression", "binary_classification"]
    target: str
    dataset_fingerprint: str | None = None
    dataset_artifact_sha256: str | None = None
    feature_columns: list[str]
    # Legacy compatibility alias.  For new runs it equals training_seed.
    seed: int
    split_seed: int | None = None
    training_seed: int | None = None
    randomness_protocol: Literal["LEGACY_COMBINED", "SINGLE_RUN_EXPLICIT", "TRAINING_VARIABILITY", "SPLIT_VARIABILITY", "COMBINED_VARIABILITY"] = "LEGACY_COMBINED"
    max_epochs: int
    learning_rate: float
    batch_size: int
    patience: int | None
    split: SplitProvenance
    model_spec: dict
    # Exact request-level fit settings used to distinguish persisted runs
    # during lost-response recovery. Optional for legacy run reopen.
    declared_training_config: dict | None = None
    normalization: dict
    # Content-addressed, train-only preprocessing payload. Optional only for
    # legacy project reopen; newly trained runs must carry this binding.
    preprocessing_artifact_sha256: str | None = None
    transform_pipeline_id: str | None = None
    leakage_audit_id: str | None = None
    training_summary: dict
    trajectory: list[EpochPoint]
    validation_metrics: dict[str, float]
    prediction_preview: list[PredictionRow]
    confusion_matrix: ConfusionMatrix | None = None
    calibration: list[CalibrationBin] = Field(default_factory=list)
    model_artifact_sha256: str
    initialization_artifact_sha256: str | None = None
    initialization_state_sha256: str | None = None
    runtime_seconds: float = Field(default=0.0, ge=0.0)
    evaluation_split: Literal["validation"] = "validation"
    scientific_note: str = (
        "Metrics shown here are validation metrics. The held-out test split remains locked and is not used for model selection."
    )
    adapter_key: str | None = None
    adapter_version: str | None = None
    adapter_provider: str | None = None
    adapter_kind: Literal["model_adapter"] | None = None
    runtime_capability_snapshot_hash: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_randomness(cls, value: object) -> object:
        if isinstance(value, dict):
            value = dict(value)
            legacy = value.get("seed")
            if value.get("split_seed") is None:
                value["split_seed"] = legacy
            if value.get("training_seed") is None:
                value["training_seed"] = legacy
            if "randomness_protocol" not in value:
                value["randomness_protocol"] = "LEGACY_COMBINED"
        return value


class TrainingStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 3
    study_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    name: str
    model_kind: str = "flat_neuro_fuzzy"
    task: Literal["regression", "binary_classification"]
    selection_metric: str
    selection_split: Literal["validation"] = "validation"
    selection_rule: Literal["max", "min"]
    seed_runs: list[TrainingRun]
    selected_run_id: UUID
    selection_reason: str
    randomness_protocol: Literal["LEGACY_COMBINED", "TRAINING_VARIABILITY", "SPLIT_VARIABILITY", "COMBINED_VARIABILITY"] = "LEGACY_COMBINED"
    split_seed: int | None = None
    training_seeds: list[int] = Field(default_factory=list)
    adapter_key: str | None = None
    adapter_version: str | None = None
    adapter_provider: str | None = None
    runtime_capability_snapshot_hash: str | None = None


class StudySeedState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    split_seed: int | None = None
    training_seed: int | None = None
    status: Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"] = "QUEUED"
    run_id: UUID | None = None
    runtime_seconds: float | None = None
    error: str | None = None


class StudyJob(BaseModel):
    """Durable asynchronous execution state for a multi-seed Study."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 7
    job_id: UUID = Field(default_factory=uuid4)
    # Client-generated idempotency key. New Studio requests bind this to the
    # durable job id so a retried POST can recover the same persisted job.
    client_request_id: UUID | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    name: str
    model_kind: str = "flat_neuro_fuzzy"
    selection_metric: str
    dataset_fingerprint: str | None = None
    status: Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"] = "QUEUED"
    cancel_requested: bool = False
    seed_states: list[StudySeedState]
    randomness_protocol: Literal["LEGACY_COMBINED", "TRAINING_VARIABILITY", "SPLIT_VARIABILITY", "COMBINED_VARIABILITY"] = "LEGACY_COMBINED"
    split_seed: int | None = None
    study_id: UUID | None = None
    error: str | None = None
    # Exact model runtime bound at job creation. Optional only for read-time
    # compatibility with historical jobs; new jobs always persist both.
    adapter_key: str | None = None
    adapter_version: str | None = None
    adapter_provider: str | None = None
    # LOCAL remains readable from v1.1. New jobs carry the canonical backend
    # identity without requiring a migration rewrite of persisted files.
    execution_backend: Literal["LOCAL"] = "LOCAL"
    execution_backend_key: str | None = None
    execution_backend_version: str | None = None
    execution_backend_provider: str | None = None
    execution_config: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    recovery_count: int = Field(default=0, ge=0)
    recovery_note: str | None = None


class CalibrationProvenance(BaseModel):
    """Describes what the calibration view is, without overstating it as calibration."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["validation_reliability_bins", "platt_scaling"] = "validation_reliability_bins"
    fit_scope: Literal["not_fitted", "validation_only"] = "not_fitted"
    status: Literal["DESCRIPTIVE_NOT_CALIBRATED", "FITTED_VALIDATION_ONLY"] = "DESCRIPTIVE_NOT_CALIBRATED"
    bin_count: int = Field(ge=0)
    parameters: dict[str, float] = Field(default_factory=dict)
    fit_sample_identity: str | None = None


class ThresholdProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_split: Literal["validation"] = "validation"
    objective: Literal["f1"] = "f1"
    candidate_rule: str = "thresholds 0.01 through 0.99"
    selected_threshold: float = Field(ge=0.0, le=1.0)
    selection_result: float
    probability_source: Literal["raw", "calibrated"] = "raw"
    fit_sample_identity: str | None = None


class CalibratedPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row: int
    source_row: int | None = None
    row_identity: str | None = None
    target: float
    raw_probability: float
    calibrated_probability: float


class CalibrationTransform(BaseModel):
    """Persisted validation-derived probability transform.

    This object is deliberately separate from the immutable Evaluation.  Its
    provenance makes it explicit that fitting and descriptive calibration
    diagnostics were performed on validation data, never on the protected
    final-test split.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    calibration_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evaluation_id: UUID
    run_id: UUID
    method: Literal["platt_scaling"] = "platt_scaling"
    source_split: Literal["validation"] = "validation"
    test_status: Literal["LOCKED_NOT_EVALUATED"] = "LOCKED_NOT_EVALUATED"
    input_kind: Literal["model_logit"] = "model_logit"
    fit_sample_count: int = Field(ge=1)
    fit_sample_identity: str
    coefficient: float
    intercept: float
    brier_before: float
    brier_after: float
    ece_before: float
    ece_after: float
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    predictions: list[CalibratedPrediction] = Field(default_factory=list)
    scientific_note: str = (
        "The calibration transform was fitted on validation data only. "
        "Its validation diagnostics are descriptive and are not final-test estimates."
    )


class ThresholdDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row: int
    target: int
    probability: float
    predicted_label: int


class DecisionThresholdPolicy(BaseModel):
    """Persisted validation-only decision threshold and its selection evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    threshold_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evaluation_id: UUID
    run_id: UUID
    calibration_id: UUID | None = None
    source_split: Literal["validation"] = "validation"
    test_status: Literal["LOCKED_NOT_EVALUATED"] = "LOCKED_NOT_EVALUATED"
    objective: Literal["f1"] = "f1"
    probability_source: Literal["raw", "calibrated"] = "raw"
    candidate_rule: str
    selected_threshold: float = Field(ge=0.0, le=1.0)
    selection_result: float
    fit_sample_identity: str
    metrics: dict[str, float]
    confusion_matrix: ConfusionMatrix
    decisions: list[ThresholdDecision] = Field(default_factory=list)
    scientific_note: str = (
        "The decision threshold was selected on validation data only. "
        "The held-out final test remained locked and was not used for threshold selection."
    )


class AnalysisEvaluation(BaseModel):
    """Immutable, run-bound validation analysis object for the Studio."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    evaluation_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: UUID
    task: Literal["regression", "binary_classification"]
    target: str
    model_kind: str | None = None
    model_artifact_sha256: str | None = None
    dataset_fingerprint: str | None = None
    dataset_artifact_sha256: str | None = None
    preprocessing_identity: str | None = None
    preprocessing_artifact_sha256: str | None = None
    split: Literal["validation"] = "validation"
    test_status: Literal["LOCKED_NOT_EVALUATED"] = "LOCKED_NOT_EVALUATED"
    metrics: dict[str, float]
    prediction_preview: list[PredictionRow]
    validation_row_count: int = Field(default=0, ge=0)
    confusion_matrix: ConfusionMatrix | None = None
    calibration: CalibrationProvenance
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    roc_curve: list[OperatingCurvePoint] = Field(default_factory=list)
    precision_recall_curve: list[OperatingCurvePoint] = Field(default_factory=list)
    threshold: ThresholdProvenance | None = None
    scientific_note: str = (
        "This is a validation analysis object. The held-out final test split remains locked and was not used for selection."
    )


class FinalTestEvaluation(BaseModel):
    """Explicit, immutable evaluation of the previously locked final-test split.

    The object records which validation-derived calibration/threshold policy was
    frozen before test access. It never contains fitting or selection state.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    final_test_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: UUID
    evaluation_id: UUID
    task: Literal["regression", "binary_classification"]
    target: str
    model_kind: str
    model_artifact_sha256: str
    dataset_fingerprint: str
    dataset_artifact_sha256: str
    preprocessing_identity: str
    preprocessing_artifact_sha256: str | None = None
    split: Literal["test"] = "test"
    status: Literal["FINAL_TEST_EVALUATED"] = "FINAL_TEST_EVALUATED"
    calibration_id: UUID | None = None
    threshold_id: UUID | None = None
    selective_policy_id: UUID | None = None
    stability_gate_policy_id: UUID | None = None
    stability_gate_evidence: "FinalTestStabilityEvidence | None" = None
    probability_source: Literal["not_applicable", "raw", "calibrated"] = "not_applicable"
    decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    metrics: dict[str, float]
    prediction_rows: list[PredictionRow]
    test_row_count: int = Field(ge=1)
    confusion_matrix: ConfusionMatrix | None = None
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    roc_curve: list[OperatingCurvePoint] = Field(default_factory=list)
    precision_recall_curve: list[OperatingCurvePoint] = Field(default_factory=list)
    test_sample_identity: str
    test_case_identity: str | None = None
    policy_identity: str
    policy_frozen_at: datetime | None = None
    dataset_test_unlock_at: datetime | None = None
    scientific_note: str = (
        "This object is the explicit final-test evaluation of a policy frozen before final-test access. "
        "No fitting, calibration fitting, threshold selection, or model selection is performed on final-test data. "
        "Additional pre-frozen policies may be evaluated only on the same frozen final-test cases; policies created after first access are blocked."
    )


class FinalTestStabilityCase(BaseModel):
    """Frozen, non-tuning application of one Stability Gate final-test case."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    source_row: int
    row_identity: str | None = None
    target: int
    selected_run_probability: float
    selected_run_class: int
    majority_class_agreement: float = Field(ge=0.0, le=1.0)
    selected_run_agreement: float = Field(ge=0.0, le=1.0)
    probability_std: float = Field(ge=0.0)
    disposition: Literal["ACCEPT", "REVIEW", "BLOCK"]
    reasons: list[Literal["LOW_CONFIDENCE", "RUN_DISAGREEMENT", "HIGH_DISPERSION", "OUT_OF_SCOPE", "INSUFFICIENT_RUN_SUPPORT"]] = Field(default_factory=list)


class FinalTestStabilityEvidence(BaseModel):
    """Evaluation-only evidence from a policy frozen before test unlock."""

    model_config = ConfigDict(extra="forbid")
    policy_id: UUID
    class_threshold_id: UUID
    decision_threshold: float = Field(ge=0.0, le=1.0)
    run_ids: list[UUID] = Field(min_length=3)
    cases: list[FinalTestStabilityCase]
    accepted_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    block_count: int = Field(ge=0)
    coverage: float = Field(ge=0.0, le=1.0)
    accepted_error: float | None = None
    accepted_false_negative_count: int = Field(ge=0)
    accepted_false_negative_rate: float | None = None
    confidence_only_accepted_error: float | None = None
    confidence_only_accepted_count: int = Field(ge=0)
    scientific_note: str = "Frozen policy application only; no final-test fitting, selection, or threshold adjustment occurred."


class ValidationCandidateSuggestion(BaseModel):
    """A validation-only shortlist aid, not an automatic policy or final-test claim."""

    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    model_kind: str
    metric: Literal["f1", "rmse"]
    direction: Literal["max", "min"]
    value: float
    candidate_count: int = Field(ge=2)
    tie_break: Literal["lowest_run_id"] = "lowest_run_id"


def validation_candidate_suggestion(
    *, task: str, alignment: str, rows: list[dict[str, float | str]],
) -> ValidationCandidateSuggestion | None:
    """Suggest only among trained runs scored on proven identical validation cases."""
    run_rows = [row for row in rows if row.get("subject_type") == "training_run"]
    if alignment != "same_cases" or len(run_rows) < 2:
        return None
    metric = "f1" if task == "binary_classification" else "rmse"
    direction = "max" if metric == "f1" else "min"
    candidates: list[tuple[float, str, dict[str, float | str]]] = []
    for row in run_rows:
        value = row.get(metric)
        run_id = row.get("run_id")
        if not isinstance(value, (float, int)) or not math.isfinite(float(value)) or not isinstance(run_id, str):
            return None
        candidates.append((float(value), str(UUID(run_id)), row))
    best = min(candidates, key=lambda item: ((-item[0] if direction == "max" else item[0]), item[1]))
    return ValidationCandidateSuggestion(
        run_id=UUID(best[1]), model_kind=str(best[2]["model_kind"]), metric=metric,
        direction=direction, value=best[0], candidate_count=len(candidates),
    )


class AnalysisComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    comparison_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    task: Literal["regression", "binary_classification"]
    target: str
    split: Literal["validation"] = "validation"
    run_ids: list[UUID] = Field(min_length=1)
    dataset_fingerprint: str | None = None
    validation_alignment: Literal["same_cases", "mixed_cases", "unknown"] = "unknown"
    validation_sample_identities: dict[str, str] = Field(default_factory=dict)
    fis_id: UUID | None = None
    fis_semantic_hash: str | None = None
    metric_rows: list[dict[str, float | str]]
    candidate_suggestion: ValidationCandidateSuggestion | None = None
    scientific_note: str = "Comparison is validation-only. Locked final test data are not included."

    @model_validator(mode="after")
    def require_two_distinct_subjects(self) -> AnalysisComparison:
        if len(set(self.run_ids)) != len(self.run_ids) or len(self.run_ids) + int(self.fis_id is not None) < 2:
            raise ValueError("AnalysisComparison requires two distinct subjects: two runs or one run and a manual FIS.")
        if (self.fis_id is None) != (self.fis_semantic_hash is None):
            raise ValueError("AnalysisComparison manual FIS ID and semantic hash must be bound together.")
        if self.schema_version < 3 and self.candidate_suggestion is not None:
            raise ValueError("Legacy AnalysisComparison cannot carry a candidate suggestion.")
        if self.schema_version >= 3 and self.candidate_suggestion != validation_candidate_suggestion(
            task=self.task, alignment=self.validation_alignment, rows=self.metric_rows,
        ):
            raise ValueError("AnalysisComparison candidate suggestion does not match its validation rows and alignment.")
        if self.candidate_suggestion is not None and self.candidate_suggestion.run_id not in self.run_ids:
            raise ValueError("AnalysisComparison candidate suggestion must reference a compared run.")
        return self


class TreePathStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: int
    feature_name: str
    threshold: float
    value: float
    decision: Literal["left", "right"]


class TreePathEvidence(BaseModel):
    """Exact deterministic execution path of a persisted declarative tree."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    evidence_id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    model_artifact_sha256: str
    preprocessing_identity: str
    input_sample: dict[str, float]
    steps: list[TreePathStep]
    leaf_id: int
    prediction: float
    class_probabilities: dict[str, float] | None = None
    label: Literal["EXACT TREE EXECUTION PATH"] = "EXACT TREE EXECUTION PATH"
