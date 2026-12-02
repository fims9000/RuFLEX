from __future__ import annotations

from pathlib import Path
from io import BytesIO, StringIO
import os
import base64
import zipfile
import hashlib
from math import isfinite
import numpy as np
import pandas as pd
import yaml

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from threading import Lock
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from pydantic import ValidationError

from uuid import UUID
from typing import Annotated, Any, Literal

from ruflex.application.projects import ProjectError, ProjectReadOnlyError, ProjectService
from ruflex.application.artifacts import ArtifactIntegrityError, ArtifactMetadata, ArtifactRecord, ArtifactRef, ArtifactStore
from ruflex.application.external_prediction import (ExternalPredictionReceipt, ExternalPredictionSummary, external_prediction_csv, list_external_predictions, load_external_prediction, run_external_prediction)
from ruflex.application.dataset_statistics import TrainDatasetStatistics, train_dataset_statistics
from ruflex.application.datasets import DataAuditReport, DatasetContract, DatasetProfile, LeakageAuditReport, SplitContract, TransformPipelineContract, build_dataset_contract, create_split_contract, inspect_dataset, list_leakage_audits, list_split_contracts, list_transform_pipeline_contracts, load_data_audit, load_dataset_contract, load_dataset_frame, load_dataset_profile, load_leakage_audit, load_split_contract, load_transform_pipeline_contract, persist_dataset_bytes, persist_dataset_contract, run_data_audit
from ruflex.application.generalization import ContractFreezeError, ContractLintReport, GeneralizationContract, GeneralizationContractError, NoveltyAxis, ScopeClassification, ScopeRule, SliceAnalysis, SliceDefinition, classify_scope, create_generalization_contract, create_slice_analysis, freeze_generalization_contract, lint_generalization_contract, load_generalization_contract, load_latest_slice_analysis, persist_generalization_contract, recommend_split_families
from ruflex.application.fis import FISError, create_default_fis, diagnose_fis, evaluate_fis, evaluate_response_surface, list_fis_revisions, load_fis, load_latest_trace, persist_fis, save_trace_artifact
from ruflex.application.fis_interop import export_matlab_fis, persist_imported_matlab_fis
from ruflex.application.model_catalog import list_model_catalog, model_capability_contracts
from ruflex.application.capabilities import RunCapabilityNegotiation, negotiate_run_capabilities
from ruflex.plugins import PluginDescriptor
from ruflex.runtime import builtin_runtime_registry
from ruflex.runtime.errors import RuntimeErrorBase, RuntimeNotFoundError
from ruflex.domain.research import ResearchPlanInput
from ruflex.domain.training import AnalysisComparison, AnalysisEvaluation, FinalTestEvaluation, CalibrationTransform, DecisionThresholdPolicy, StudyJob, TrainingRun, TrainingStudy, TreePathEvidence
from ruflex.application.jobs import Job
from ruflex.domain.evidence import ExplanationCheck, ExplanationContract
from ruflex.domain.evidence import ExplanationReproducibilityAnalysis
from ruflex.domain.behavior import BehaviorRevisionComparison, BehaviorSpec, BehaviorSpecResult
from ruflex.domain.selective import SelectiveDecision, SelectivePredictionPolicy
from ruflex.domain.stability import StabilityGateApplication, StabilityGatePolicy, StudyStabilityAnalysis
from ruflex.domain.demo import ConditionMonitoringDemo
from ruflex.domain.exhaustive import ExhaustiveLabResult
from ruflex.domain.assurance import AssuranceCase
from ruflex.domain.verification import VerificationBundle, VerificationBundleValidation
from ruflex.domain.expert_correction import ExpertCorrectionResult, ExpertCorrectionRevision
from ruflex.domain.strict_expert_rules import ExpertBound, ExpertFineTuneConfig, ExpertModelRevision, ExpertPrediction
from ruflex.domain.native_initialization import InitializationSettings, InitializationDraft, InitializedFit
from ruflex.domain.native_parameters import NativeSelection, NativePreviewRequest, NativeCommitRequest
from ruflex.domain.expert_comparison import ExpertRevisionComparison
from ruflex.domain.fis import FISEvaluation, FISSpec, ResponseSurface
from ruflex.application.workspace_sessions import WorkspaceSession, WorkspaceSessionError, WorkspaceSessionService
from ruflex.domain.project import ProjectIntegrityReport, ProjectSummary
from ruflex.domain.lineage import LineageGraph
from ruflex.application.lineage import build_project_lineage

Seed = Annotated[int, Field(ge=0, le=4_294_967_295)]


class CreateProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)


class OpenProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    read_only: bool = False


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: UUID


class ValidateVerificationBundleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)


class UpdateProjectMetadataRequest(SessionRequest):
    description: str | None = Field(default=None, max_length=4000)


class IngestTextArtifactRequest(SessionRequest):
    text: str = Field(max_length=1_000_000)
    media_type: str = "text/plain"
    original_name: str | None = Field(default=None, max_length=255)


class InspectCsvRequest(SessionRequest):
    csv_text: str = Field(min_length=1, max_length=2_000_000)


class ConfirmDatasetRequest(SessionRequest):
    csv_text: str = Field(min_length=1, max_length=2_000_000)
    target: str = Field(min_length=1)
    task: str
    id_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)


class ImportDatasetRequest(SessionRequest):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=8_000_000)
    target: str = Field(min_length=1)
    task: str
    id_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)


class InspectDatasetFileRequest(SessionRequest):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=8_000_000)


class ExternalPredictionRequest(InspectDatasetFileRequest):
    model_config = ConfigDict(extra="forbid")
    run_id: UUID
    external_data_confirmed: Literal[True]


class DatasetInspection(BaseModel):
    profile: DatasetProfile


class DatasetConfirmation(BaseModel):
    contract: DatasetContract
    audit: DataAuditReport

class CreateSplitContractRequest(SessionRequest):
    family: Literal["RANDOM", "GROUP", "TEMPORAL", "SITE_HOLDOUT", "DEVICE_HOLDOUT", "SPATIAL", "REGIME"]
    split_seed: Seed = 42
    validation_fraction: float = Field(default=.2, gt=0., lt=1.)
    test_fraction: float = Field(default=.2, ge=0., lt=1.)
    group_column: str | None = None
    time_column: str | None = None
    site_column: str | None = None
    device_column: str | None = None
    spatial_column: str | None = None
    regime_column: str | None = None


class CreateGeneralizationContractRequest(SessionRequest):
    intended_use: str = Field(min_length=1)
    novelty_axes: list[NoveltyAxis] = Field(min_length=1)
    supported_scope: list[ScopeRule] = Field(default_factory=list)
    forbidden_scope: list[ScopeRule] = Field(default_factory=list)
    required_subgroups: list[ScopeRule] = Field(default_factory=list)
    unsupported_action: str = "BLOCK"


class ClassifyGeneralizationScopeRequest(SessionRequest):
    sample_metadata: dict[str, Any]


class GeneralizationContractResponse(BaseModel):
    contract: GeneralizationContract
    lint: ContractLintReport
    recommendations: list


class DatasetState(BaseModel):
    profile: DatasetProfile
    contract: DatasetContract
    audit: DataAuditReport
    preview: list[dict]


def _inspect_zip_workbook(raw: bytes) -> None:
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > 1_000:
                raise ValueError("XLSX has too many archive entries.")
            expanded = sum(item.file_size for item in entries)
            if expanded > 50_000_000:
                raise ValueError("XLSX expanded size exceeds the Product V1 import limit.")
            for item in entries:
                if item.filename.startswith("/") or ".." in Path(item.filename).parts:
                    raise ValueError("XLSX contains an unsafe archive path.")
                if item.compress_size and item.file_size / item.compress_size > 100:
                    raise ValueError("XLSX contains a suspicious compression ratio.")
    except zipfile.BadZipFile as error:
        raise ValueError("XLSX is not a valid ZIP workbook.") from error


def _decode_dataset_upload(filename: str, content_base64: str) -> tuple[bytes, str, str]:
    try:
        raw = base64.b64decode(content_base64, validate=True)
    except ValueError as error:
        raise ValueError("Dataset upload is not valid base64.") from error
    if len(raw) > 5_000_000:
        raise ValueError("Dataset upload exceeds the 5 MB Product V1 import limit.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        if raw.startswith(b"PK\x03\x04"):
            raise ValueError("Dataset extension/content mismatch: CSV upload is a ZIP-based file.")
        source_format, media_type = "csv", "text/csv"
    elif suffix == ".xlsx":
        if not raw.startswith(b"PK\x03\x04"):
            raise ValueError("Dataset extension/content mismatch: XLSX must be a ZIP-based workbook.")
        _inspect_zip_workbook(raw)
        source_format, media_type = "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        raise ValueError("Product V1 dataset import accepts only .csv and .xlsx files.")
    return raw, source_format, media_type


def _read_dataset_upload(filename: str, content_base64: str) -> tuple[bytes, pd.DataFrame, str, str]:
    raw, source_format, media_type = _decode_dataset_upload(filename, content_base64)
    frame = pd.read_csv(BytesIO(raw)) if source_format == "csv" else pd.read_excel(BytesIO(raw))
    return raw, frame, source_format, media_type


class CreateFISRequest(SessionRequest):
    name: str = Field(default="Risk FIS", min_length=1, max_length=200)
    input_columns: list[str] | None = None


class SaveFISRequest(SessionRequest):
    spec: FISSpec


class ImportMatlabFISRequest(SessionRequest):
    source: str = Field(min_length=1, max_length=5_000_000)


class EvaluateFISRequest(SessionRequest):
    inputs: dict[str, float]
    persist_trace: bool = True


class ExpertCorrectionRequest(SessionRequest):
    locked_rule_ids: list[UUID] = Field(default_factory=list)
    seed: int = 42
    validation_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_fraction: float = Field(default=0.2, ge=0.0, lt=1.0)
    source_explanation_id: UUID | None = None


class FISEvaluationResponse(BaseModel):
    evaluation: FISEvaluation
    trace_artifact_sha256: str | None = None


class ResponseSurfaceRequest(SessionRequest):
    spec: FISSpec
    x_variable: str = Field(min_length=1)
    y_variable: str = Field(min_length=1)
    fixed_inputs: dict[str, float] = Field(default_factory=dict)
    resolution: int = Field(default=31, ge=2, le=101)


class TrainModelRequest(SessionRequest):
    model_kind: str = Field(default="flat_neuro_fuzzy", pattern=r"^[a-z][a-z0-9_]{2,80}$")
    adapter_key: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{2,80}$")
    seed: Seed = 42
    split_seed: Seed | None = None
    training_seed: Seed | None = None
    split_contract_id: UUID | None = None
    rigor_profile: Literal["EXPLORATORY", "CONFIRMATORY", "HIGH_ASSURANCE_LIKE"] = "CONFIRMATORY"
    normalization: Literal["none", "standard", "minmax"] = "standard"
    max_epochs: int = Field(default=20, ge=1, le=2000)
    learning_rate: float = Field(default=0.01, gt=0.0, le=1.0)
    batch_size: int = Field(default=32, ge=1, le=100000)
    patience: int | None = Field(default=8, ge=1, le=2000)
    validation_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_fraction: float = Field(default=0.2, ge=0.0, lt=1.0)
    max_rules: int = Field(default=8, ge=1, le=128)
    membership_kind: Literal["gaussian", "sigmoid"] = "gaussian"
    n_estimators: int | None = Field(default=None, ge=1, le=5000)
    max_depth: int | None = Field(default=None, ge=1, le=1000)
    hidden_units: int = Field(default=32, ge=2, le=512)

    @model_validator(mode="after")
    def validate_split_fractions(self) -> "TrainModelRequest":
        if self.membership_kind != "gaussian" and self.model_kind != "flat_neuro_fuzzy":
            raise ValueError("Sigmoid membership is supported only by Flat NF.")
        if self.validation_fraction + self.test_fraction >= 1.0:
            raise ValueError("validation_fraction + test_fraction must leave a non-empty TRAIN fraction.")
        return self


class MultiSeedStudyRequest(TrainModelRequest):
    client_request_id: UUID | None = None
    name: str = Field(default="Multi-seed study", min_length=1, max_length=200)
    seeds: list[Seed] = Field(min_length=3, max_length=32)
    selection_metric: str = Field(default="f1")
    randomness_protocol: Literal["LEGACY_COMBINED", "TRAINING_VARIABILITY", "SPLIT_VARIABILITY", "COMBINED_VARIABILITY"] = "LEGACY_COMBINED"
    execution_backend_key: str = Field(default="local_executor", pattern=r"^[a-z][a-z0-9_]{2,80}$")


class CreateAnalysisEvaluationRequest(SessionRequest):
    run_id: UUID


class CreateAnalysisComparisonRequest(SessionRequest):
    run_ids: list[UUID] = Field(min_length=1)
    include_active_fis: bool = False
    expected_fis_id: UUID | None = None
    expected_fis_semantic_hash: str | None = None


class FitAnalysisCalibrationRequest(SessionRequest):
    evaluation_id: UUID


class SelectAnalysisThresholdRequest(SessionRequest):
    evaluation_id: UUID
    calibration_id: UUID | None = None
    objective: Literal["f1"] = "f1"


class CreateSelectivePolicyRequest(SessionRequest):
    evaluation_id: UUID
    confidence_cutoff: float = Field(ge=0.5, le=1.0)
    calibration_id: UUID | None = None
    threshold_id: UUID | None = None


class CreateStudyStabilityAnalysisRequest(SessionRequest):
    study_id: UUID
    evaluation_id: UUID | None = None
    threshold_id: UUID | None = None
    high_confidence_threshold: float = Field(default=0.9, ge=0.5, le=1.0)
    unstable_agreement_threshold: float = Field(default=0.8, gt=0.0, le=1.0)


class CreateStabilityGatePolicyRequest(SessionRequest):
    analysis_id: UUID
    evaluation_id: UUID
    calibration_id: UUID | None = None
    min_confidence: float = Field(default=0.9, ge=0.5, le=1.0)
    min_class_agreement: float = Field(default=0.8, gt=0.0, le=1.0)
    max_probability_std: float = Field(default=0.15, ge=0.0)


class ApplyStabilityGatePolicyRequest(SessionRequest):
    policy_id: UUID
    sample: dict[str, float] = Field(min_length=1)
    metadata: dict[str, object] = Field(default_factory=dict)
    generalization_contract_id: UUID | None = None


class ApplySelectivePolicyRequest(SessionRequest):
    policy_id: UUID
    sample: dict[str, float] = Field(min_length=1)
    metadata: dict[str, object] = Field(default_factory=dict)
    generalization_contract_id: UUID | None = None

class RunConditionMonitoringDemoRequest(SessionRequest):
    telemetry: dict[str, float] = Field(min_length=1)
    policy_id: UUID | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    generalization_contract_id: UUID | None = None


class EvaluateFinalTestRequest(SessionRequest):
    evaluation_id: UUID
    calibration_id: UUID | None = None
    threshold_id: UUID | None = None
    selective_policy_id: UUID | None = None
    stability_gate_policy_id: UUID | None = None


class TreePathTraceRequest(SessionRequest):
    run_id: UUID
    sample: dict[str, float] = Field(min_length=1)


class CreateOcclusionExplanationRequest(SessionRequest):
    run_id: UUID
    sample: dict[str, float] = Field(min_length=1)


class CreatePosthocExplanationRequest(SessionRequest):
    run_id: UUID
    sample: dict[str, float] = Field(min_length=1)
    method: str = Field(default="occlusion", pattern=r"^[a-z][a-z0-9_]{2,80}$")
    execution_backend_key: str = Field(default="local_executor", pattern=r"^[a-z][a-z0-9_]{2,80}$")


class CheckExplanationRequest(SessionRequest):
    explanation_id: UUID
    validator_key: str = Field(default="native_explanation_validator", pattern=r"^[a-z][a-z0-9_]{2,80}$")
    execution_backend_key: str = Field(default="local_executor", pattern=r"^[a-z][a-z0-9_]{2,80}$")


class StartEvidenceJobRequest(SessionRequest):
    """An evidence operation bound to a persisted execution backend."""
    execution_backend_key: str = Field(default="local_executor", pattern=r"^[a-z][a-z0-9_]{2,80}$")


class CreateExplanationReproducibilityRequest(SessionRequest):
    explanation_ids: list[UUID] = Field(min_length=4, max_length=256)

class RunExhaustiveLabRequest(SessionRequest):
    kind: Literal["decision_tree_structure", "fis_discrete_grid"]
    run_id: UUID | None = None
    grid_points: int = Field(default=3, ge=2, le=9)
    max_states: int = Field(default=10_000, ge=1, le=1_000_000)


class CreateBehaviorSpecRequest(SessionRequest):
    run_id: UUID | None = None
    fis_id: UUID | None = None
    fis_semantic_hash: str | None = None
    name: str = Field(min_length=1, max_length=200)
    kind: Literal["output_range", "monotonic_pair", "invariance_pair", "symmetry_pair", "bounded_perturbation", "categorical_invariance", "forbidden_region", "required_order", "domain_constraint", "regression_case", "batch_regression_suite"]
    sample: dict[str, float] = Field(min_length=1)
    comparison_sample: dict[str, float] | None = None
    minimum: float | None = None
    maximum: float | None = None
    expected_direction: Literal["nondecreasing", "nonincreasing"] | None = None
    maximum_delta: float | None = Field(default=None, ge=0.0)
    cases: list[dict[str, Any]] = Field(default_factory=list)
    tolerance: float = Field(default=1e-9, ge=0.0)
    rationale: str = Field(min_length=1, max_length=2000)


class RunBehaviorSpecRequest(SessionRequest):
    spec_id: UUID


class CompareBehaviorResultsRequest(SessionRequest):
    baseline_result_id: UUID
    candidate_result_id: UUID


class CreateSliceAnalysisRequest(SessionRequest):
    evaluation_id: UUID
    metric: str | None = None
    definitions: list[SliceDefinition] = Field(min_length=1)


def _studio_cors_origins(studio_port: str | None = None) -> list[str]:
    origins = [f"http://{host}:{port}" for port in (5173, 5174) for host in ("localhost", "127.0.0.1")]
    selected_port = os.environ.get("RUFLEX_STUDIO_PORT") if studio_port is None else studio_port
    if selected_port:
        if not selected_port.isascii() or not selected_port.isdecimal() or not 0 < int(selected_port) < 65536:
            raise RuntimeError("RUFLEX_STUDIO_PORT must be a valid local TCP port.")
        origins.extend(f"http://{host}:{int(selected_port)}" for host in ("localhost", "127.0.0.1"))
    return list(dict.fromkeys(origins))


app = FastAPI(title="RuFLEX Studio API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_studio_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
project_service = ProjectService()
service = WorkspaceSessionService(project_service)


# The local Windows Alpha is a single-process, single-writer product. Serialize
# session-bound requests against other HTTP writes and the existing local executor.
# Cancellation uses its existing cooperative route; no worker is killed here.
_alpha_guard = Lock()
_alpha_writers: set[Path] = set()


class AlphaProjectRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request):
            if os.environ.get("RUFLEX_WINDOWS_ALPHA") != "1" or request.method != "POST":
                return await handler(request)
            path = request.url.path
            # Only this request-owned preview is exempt from the writer gate.
            # Its handler validates the session, then computes solely from the
            # submitted FISSpec/axes/inputs; it never reads the active model or
            # opens/writes an artifact. Keep every persisted operation guarded.
            if path == "/api/projects/fis/response-surface":
                return await handler(request)
            try:
                sid = request.path_params.get("session_id")
                if not sid:
                    body = await request.json()
                    sid = body.get("session_id") if isinstance(body, dict) else None
                root = service.get(UUID(str(sid))).project.root.resolve() if sid else None
            except (ValueError, TypeError, ProjectError):
                return await handler(request)  # existing typed request validation
            if root is None:
                return await handler(request)
            from ruflex.application.execution import local_executor
            with _alpha_guard:
                if root in _alpha_writers or (not path.endswith("/cancel") and local_executor.project_active(root)):
                    raise HTTPException(409, detail={"code": "PROJECT_BUSY", "message": "Дождитесь завершения текущей операции в проекте."})
                _alpha_writers.add(root)
            try:
                return await handler(request)
            finally:
                with _alpha_guard:
                    _alpha_writers.discard(root)
        return guarded


app.router.route_class = AlphaProjectRoute


class ProjectSessionSummary(ProjectSummary):
    session_id: UUID


def _error_code(*, status_code: int, detail: object) -> str:
    """Map HTTP failures to a stable product code without discarding detail.

    The API has historically exposed human-readable ``detail`` strings.  Keep
    those strings for compatibility, but give Studio and SDK clients a
    machine-readable branch point for recoverable product states.
    """

    if isinstance(detail, dict) and isinstance(detail.get("code"), str):
        return detail["code"]
    message = str(detail).lower()
    if "test" in message and ("opened" in message or "unlock" in message):
        return "TEST_ALREADY_OPENED"
    if "policy" in message and ("frozen" in message or "locked" in message):
        return "POLICY_FROZEN"
    if "not applicable" in message:
        return "NOT_APPLICABLE"
    if "capability" in message and ("unavailable" in message or "unsupported" in message):
        return "CAPABILITY_UNAVAILABLE"
    if "hash" in message and ("mismatch" in message or "invalid" in message):
        return "HASH_MISMATCH"
    if "provenance" in message or "lineage" in message:
        return "BROKEN_PROVENANCE"
    if "artifact" in message and ("missing" in message or "not found" in message):
        return "ARTIFACT_MISSING"
    if status_code == 403:
        return "PROJECT_READ_ONLY"
    if status_code == 404:
        return "RESOURCE_NOT_FOUND"
    if status_code == 409:
        return "INVALID_STATE"
    if status_code == 422:
        return "VALIDATION_FAILED"
    return "PRODUCT_ERROR"


@app.exception_handler(HTTPException)
async def product_http_exception_handler(_: Request, error: HTTPException) -> JSONResponse:
    """Return typed errors while retaining the legacy ``detail`` payload."""

    return JSONResponse(
        status_code=error.status_code,
        content={"code": _error_code(status_code=error.status_code, detail=error.detail), "detail": error.detail},
        headers=error.headers,
    )


@app.exception_handler(RequestValidationError)
async def product_request_validation_handler(_: Request, error: RequestValidationError) -> JSONResponse:
    # Validation errors can echo non-finite input (e.g. JSON 1e999). Keep
    # diagnostics JSON-safe without accepting or changing the request value.
    detail = jsonable_encoder(error.errors(), custom_encoder={
        Exception: str, float: lambda value: value if isfinite(value) else str(value),
    })
    return JSONResponse(status_code=422, content={"code": "REQUEST_INVALID", "detail": detail})


def _project_error(error: ProjectError) -> HTTPException:
    if isinstance(error, WorkspaceSessionError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, ProjectReadOnlyError):
        return HTTPException(status_code=403, detail=str(error))
    return HTTPException(status_code=422, detail=str(error))


def _runtime_error(error: RuntimeErrorBase) -> HTTPException:
    """Stable typed runtime failure with no internal traceback disclosure."""
    return HTTPException(status_code=422, detail={"code": error.code, "message": error.message})


def _session_summary(session: WorkspaceSession) -> ProjectSessionSummary:
    return ProjectSessionSummary(**session.project.summary().model_dump(), session_id=session.session_id)


def _require_trainable_model(model_kind: str, adapter_key: str | None = None) -> None:
    if model_kind == "deep_fuzzy_feature_learning":
        raise HTTPException(status_code=422, detail={"code": "CAPABILITY_UNAVAILABLE", "message": "Deep topology is configured and trained through the native Research Studio plan API."})
    registry = builtin_runtime_registry()
    try:
        adapter = registry.resolve_model_adapter(adapter_key) if adapter_key is not None else registry.resolve_training_model_kind(model_kind)
    except RuntimeNotFoundError as error:
        if adapter_key is None:
            raise HTTPException(status_code=422, detail={"code": "CAPABILITY_UNAVAILABLE", "message": f"No registered model adapter supports {model_kind!r}."}) from error
        raise _runtime_error(error) from error
    except RuntimeErrorBase as error:
        raise _runtime_error(error) from error
    if model_kind not in adapter.descriptor.training_model_kinds:
        raise HTTPException(status_code=422, detail={"code": "RUNTIME_INCOMPATIBLE", "message": f"Adapter {adapter.descriptor.identity.key!r} is incompatible with model kind {model_kind!r}."})
    if not adapter.descriptor.available or not adapter.descriptor.capabilities.get("fit", False):
        reason = adapter.descriptor.unavailability_reason or "The registered adapter does not declare fit capability."
        raise HTTPException(status_code=422, detail={"code": "CAPABILITY_UNAVAILABLE", "message": reason})


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ruflex-studio"}


@app.get("/api/model-catalog")
def get_model_catalog() -> list[dict]:
    return list_model_catalog()


@app.get("/api/models")
def get_models() -> list[dict]:
    """Trusted runtime contracts for dynamic model selection clients."""
    contracts = [contract.to_dict() for contract in model_capability_contracts()]
    for descriptor in builtin_runtime_registry().model_descriptors():
        matching = None
        if descriptor.identity.provider == "ruflex.builtin":
            matching = next((item for item in contracts if set(item.get("training_model_kinds", [])) & set(descriptor.training_model_kinds)), None)
        runtime_fields = {
            "capabilities": descriptor.capabilities,
            "supported_explainers": list(descriptor.supported_explainers),
            "model_kind_tasks": {kind: list(tasks) for kind, tasks in descriptor.model_kind_tasks.items()},
            "available": descriptor.available,
            "unavailability_reason": descriptor.unavailability_reason,
            "adapter_key": descriptor.identity.key,
            "adapter_version": descriptor.identity.version,
        }
        if matching is not None:
            matching.update(runtime_fields)
            continue
        contracts.append({
            "key": descriptor.identity.key, "display_name": descriptor.identity.key.replace("_", " ").title(), "version": descriptor.identity.version,
            "provider": descriptor.identity.provider, "family": descriptor.family, "supported_tasks": list(descriptor.supported_tasks),
            "training_model_kinds": list(descriptor.training_model_kinds), "input_modalities": list(descriptor.input_modalities),
            **runtime_fields, "export_formats": [],
            "config_schema": descriptor.config_schema, "defaults": descriptor.defaults, "parameter_constraints": descriptor.parameter_constraints,
            "optional_dependencies": list(descriptor.optional_dependencies), "evidence_objects_produced": list(descriptor.evidence_objects_produced), "limitations": list(descriptor.limitations),
        })
    return contracts


@app.get("/api/models/{model_kind}")
def get_model(model_kind: str) -> dict:
    """Resolve a concrete training key through the runtime capability source."""
    for item in get_models():
        if model_kind in item.get("training_model_kinds", []) or model_kind in {item.get("key"), item.get("adapter_key")}:
            return item
    raise HTTPException(status_code=404, detail=f"Model capability is unavailable: {model_kind!r} is not registered.")


@app.get("/api/capabilities")
def get_capabilities() -> dict[str, object]:
    return {"schema_version": 1, "models": get_models()}


@app.get("/api/runtime")
def get_runtime() -> dict[str, object]:
    return builtin_runtime_registry().snapshot()


@app.get("/api/runtime/models")
def get_runtime_models() -> list[dict[str, object]]:
    return [item.model_dump(mode="json") for item in builtin_runtime_registry().model_descriptors()]


@app.get("/api/runtime/explainers")
def get_runtime_explainers() -> list[dict[str, object]]:
    return [item.model_dump(mode="json") for item in builtin_runtime_registry().component_descriptors("explainer")]


@app.get("/api/runtime/validators")
def get_runtime_validators() -> list[dict[str, object]]:
    return [item.model_dump(mode="json") for item in builtin_runtime_registry().component_descriptors("explanation_validator")]


@app.get("/api/runtime/backends")
def get_runtime_backends() -> list[dict[str, object]]:
    return [item.model_dump(mode="json") for item in builtin_runtime_registry().component_descriptors("execution_backend")]


@app.get("/api/runtime/{kind}/{key}")
def get_runtime_component(kind: str, key: str) -> dict[str, object]:
    try:
        if kind == "models":
            return builtin_runtime_registry().resolve_model_adapter(key).descriptor.model_dump(mode="json")
        component_kind = {
            "explainers": "explainer",
            "validators": "explanation_validator",
            "backends": "execution_backend",
        }.get(kind)
        if component_kind is not None:
            return builtin_runtime_registry().resolve_component(component_kind, key).model_dump(mode="json")
    except (RuntimeErrorBase, StopIteration) as error:
        raise _runtime_error(error) from error
    raise HTTPException(status_code=404, detail={"code": "RUNTIME_NOT_FOUND", "message": f"Runtime component {kind}/{key!r} is not registered."})


@app.get("/api/plugins", response_model=list[PluginDescriptor])
def get_plugin_catalog() -> list[PluginDescriptor]:
    from ruflex.application.evidence import list_explanation_validator_plugins

    return list_explanation_validator_plugins()


@app.get("/api/plugins/{key}", response_model=PluginDescriptor)
def get_plugin(key: str) -> PluginDescriptor:
    from ruflex.application.evidence import get_explanation_validator_plugin
    try:
        return get_explanation_validator_plugin(key)
    except Exception as error:
        raise HTTPException(status_code=404, detail=f"Plugin capability is unavailable: {key!r} is not registered.") from error


@app.post("/api/projects", response_model=ProjectSessionSummary, status_code=201)
def create_project(request: CreateProjectRequest) -> ProjectSessionSummary:
    try:
        return _session_summary(service.create(Path(request.path), name=request.name, description=request.description))
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/open", response_model=ProjectSessionSummary)
def open_project(request: OpenProjectRequest) -> ProjectSessionSummary:
    try:
        return _session_summary(service.open(Path(request.path), read_only=request.read_only))
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/save", response_model=ProjectSessionSummary)
def save_project(request: SessionRequest) -> ProjectSessionSummary:
    try:
        return _session_summary(service.save(request.session_id))
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/metadata", response_model=ProjectSessionSummary)
def update_project_metadata(request: UpdateProjectMetadataRequest) -> ProjectSessionSummary:
    try:
        return _session_summary(service.update_metadata(request.session_id, description=request.description))
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/close", status_code=204)
def close_project(request: SessionRequest) -> None:
    try:
        service.close(request.session_id)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/artifacts", response_model=list[ArtifactRecord])
def list_artifacts(session_id: UUID) -> list[ArtifactRecord]:
    try:
        return ArtifactStore(service.get(session_id).project.root).list_records()
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/lineage", response_model=LineageGraph)
def get_project_lineage(session_id: UUID) -> LineageGraph:
    try:
        return build_project_lineage(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/integrity", response_model=ProjectIntegrityReport)
def get_project_integrity(session_id: UUID) -> ProjectIntegrityReport:
    from ruflex.application.project_integrity import inspect_project_integrity
    try:
        return inspect_project_integrity(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/artifacts/text", response_model=ArtifactRef, status_code=201)
def ingest_text_artifact(request: IngestTextArtifactRequest) -> ArtifactRef:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot receive an artifact.")
        return ArtifactStore(session.project.root).ingest_bytes(
            request.text.encode("utf-8"),
            metadata=ArtifactMetadata(media_type=request.media_type, original_name=request.original_name, source_kind="generated"),
        )
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/dataset/inspect", response_model=DatasetInspection)
def inspect_csv_dataset(request: InspectCsvRequest) -> DatasetInspection:
    try:
        service.get(request.session_id)
        digest = hashlib.sha256(request.csv_text.encode("utf-8")).hexdigest()
        return DatasetInspection(profile=inspect_dataset(pd.read_csv(StringIO(request.csv_text)), source_artifact_sha256=digest))
    except (ProjectError, ValueError, pd.errors.ParserError) as error:
        raise _project_error(error) if isinstance(error, ProjectError) else HTTPException(status_code=422, detail=f"CSV inspection failed: {error}")


@app.post("/api/projects/dataset/import/inspect", response_model=DatasetInspection)
def inspect_dataset_file(request: InspectDatasetFileRequest) -> DatasetInspection:
    try:
        service.get(request.session_id)
        raw, frame, _, _ = _read_dataset_upload(request.filename, request.content_base64)
        digest = hashlib.sha256(raw).hexdigest()
        return DatasetInspection(profile=inspect_dataset(frame, source_artifact_sha256=digest))
    except (ProjectError, ValueError, pd.errors.ParserError) as error:
        raise _project_error(error) if isinstance(error, ProjectError) else HTTPException(status_code=422, detail=f"Dataset import inspection failed: {error}")


@app.post("/api/projects/dataset/confirm", response_model=DatasetConfirmation)
def confirm_csv_dataset(request: ConfirmDatasetRequest) -> DatasetConfirmation:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot receive a dataset contract.")
        raw = request.csv_text.encode("utf-8")
        frame = pd.read_csv(StringIO(request.csv_text))
        digest = hashlib.sha256(raw).hexdigest()
        profile = inspect_dataset(frame, source_artifact_sha256=digest)
        contract = build_dataset_contract(profile, target=request.target, task=request.task, id_columns=request.id_columns, excluded_columns=request.excluded_columns)
        audit = run_data_audit(contract, frame)
        reference = persist_dataset_bytes(session.project.root, raw, original_name="studio-dataset.csv")
        if reference.sha256 != digest:
            raise ValueError("Stored dataset artifact identity differs from the inspected upload.")
        persist_dataset_contract(session.project.root, contract, audit, profile)
        return DatasetConfirmation(contract=contract, audit=audit)
    except (ProjectError, ValueError, pd.errors.ParserError) as error:
        raise _project_error(error) if isinstance(error, ProjectError) else HTTPException(status_code=422, detail=f"Dataset confirmation failed: {error}")


@app.post("/api/projects/dataset/import", response_model=DatasetConfirmation)
def import_dataset(request: ImportDatasetRequest) -> DatasetConfirmation:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot receive a dataset contract.")
        raw, frame, source_format, media_type = _read_dataset_upload(request.filename, request.content_base64)
        digest = hashlib.sha256(raw).hexdigest()
        profile = inspect_dataset(frame, source_artifact_sha256=digest)
        contract = build_dataset_contract(profile, target=request.target, task=request.task, id_columns=request.id_columns, excluded_columns=request.excluded_columns, source_format=source_format)
        audit = run_data_audit(contract, frame)
        reference = persist_dataset_bytes(session.project.root, raw, original_name=Path(request.filename).name, media_type=media_type)
        if reference.sha256 != digest:
            raise ValueError("Stored dataset artifact identity differs from the inspected upload.")
        persist_dataset_contract(session.project.root, contract, audit, profile)
        return DatasetConfirmation(contract=contract, audit=audit)
    except (ProjectError, ValueError, pd.errors.ParserError) as error:
        raise _project_error(error) if isinstance(error, ProjectError) else HTTPException(status_code=422, detail=f"Dataset import failed: {error}")


@app.get("/api/projects/{session_id}/dataset", response_model=DatasetState)
def get_dataset_state(session_id: UUID) -> DatasetState:
    try:
        session = service.get(session_id)
        frame = load_dataset_frame(session.project.root)
        preview = frame.head(50).where(pd.notna(frame.head(50)), None).to_dict(orient="records")
        return DatasetState(
            profile=load_dataset_profile(session.project.root),
            contract=load_dataset_contract(session.project.root),
            audit=load_data_audit(session.project.root),
            preview=preview,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No confirmed dataset is stored in this project.") from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=f"Stored dataset could not be loaded: {error}") from error


@app.get("/api/projects/{session_id}/dataset/statistics", response_model=TrainDatasetStatistics)
def get_train_dataset_statistics(session_id: UUID, split_id: UUID | None = None, run_id: UUID | None = None) -> TrainDatasetStatistics:
    from ruflex.application.training import TrainingError
    try:
        return train_dataset_statistics(service.get(session_id).project.root, split_id=split_id, run_id=run_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Selected dataset, split, or run is unavailable.") from error
    except (ValueError, OSError, KeyError, TypeError, RuntimeErrorBase, ArtifactIntegrityError, TrainingError) as error:
        raise HTTPException(status_code=422, detail=f"TRAIN statistics unavailable: {error}") from error


@app.post("/api/projects/dataset/splits", response_model=SplitContract, status_code=201)
def create_project_split_contract(request: CreateSplitContractRequest) -> SplitContract:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot create a split contract.")
        return create_split_contract(
            session.project.root, family=request.family, split_seed=request.split_seed,
            validation_fraction=request.validation_fraction, test_fraction=request.test_fraction,
            group_column=request.group_column, time_column=request.time_column, site_column=request.site_column,
            device_column=request.device_column, spatial_column=request.spatial_column, regime_column=request.regime_column,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Split-contract creation failed: {error}") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Split-contract persistence failed; verify the saved split before retrying.") from error


@app.get("/api/projects/{session_id}/dataset/splits", response_model=list[SplitContract])
def list_project_split_contracts(session_id: UUID) -> list[SplitContract]:
    try:
        return list_split_contracts(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=f"Persisted split provenance is invalid: {error}") from error


@app.get("/api/projects/{session_id}/dataset/splits/{split_id}", response_model=SplitContract)
def get_project_split_contract(session_id: UUID, split_id: UUID) -> SplitContract:
    try:
        return load_split_contract(service.get(session_id).project.root, split_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=404, detail=f"Split contract is unavailable: {error}") from error


@app.get("/api/projects/{session_id}/dataset/transforms", response_model=list[TransformPipelineContract])
def list_project_transform_pipelines(session_id: UUID) -> list[TransformPipelineContract]:
    try:
        return list_transform_pipeline_contracts(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=f"Persisted transform provenance is invalid: {error}") from error


@app.get("/api/projects/{session_id}/dataset/transforms/{pipeline_id}", response_model=TransformPipelineContract)
def get_project_transform_pipeline(session_id: UUID, pipeline_id: UUID) -> TransformPipelineContract:
    try:
        return load_transform_pipeline_contract(service.get(session_id).project.root, pipeline_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=404, detail=f"Transform pipeline is unavailable: {error}") from error


@app.get("/api/projects/{session_id}/dataset/leakage-audits", response_model=list[LeakageAuditReport])
def list_project_leakage_audits(session_id: UUID) -> list[LeakageAuditReport]:
    try:
        return list_leakage_audits(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=f"Persisted leakage-audit provenance is invalid: {error}") from error


@app.get("/api/projects/{session_id}/dataset/leakage-audits/{audit_id}", response_model=LeakageAuditReport)
def get_project_leakage_audit(session_id: UUID, audit_id: UUID) -> LeakageAuditReport:
    try:
        return load_leakage_audit(service.get(session_id).project.root, audit_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=404, detail=f"Leakage audit is unavailable: {error}") from error


@app.get("/api/projects/{session_id}/dataset/features/{feature_name}/range")
def get_dataset_feature_range(session_id: UUID, feature_name: str) -> dict[str, float]:
    try:
        session = service.get(session_id)
        contract = load_dataset_contract(session.project.root)
        if feature_name not in contract.feature_columns:
            raise FISError(f"{feature_name!r} is not a DatasetContract feature.")
        values = pd.to_numeric(load_dataset_frame(session.project.root)[feature_name], errors="coerce").dropna()
        if values.empty or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise FISError(f"{feature_name!r} has no finite numeric values for a FIS range.")
        minimum, maximum = float(values.min()), float(values.max())
        if minimum >= maximum:
            raise FISError(f"{feature_name!r} must have at least two distinct numeric values.")
        return {"minimum": minimum, "maximum": maximum}
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, KeyError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/default", response_model=FISSpec, status_code=201)
def create_default_project_fis(request: CreateFISRequest) -> FISSpec:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot create a FIS.")
        return create_default_fis(session.project.root, name=request.name, input_columns=request.input_columns)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/active", response_model=FISSpec)
def get_active_project_fis(session_id: UUID) -> FISSpec:
    try:
        session = service.get(session_id)
        return load_fis(session.project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/import/matlab")
def import_matlab_fis(request: ImportMatlabFISRequest) -> dict:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot import a FIS.")
        result = persist_imported_matlab_fis(session.project.root, request.source)
        return {
            "spec": None if result.spec is None else result.spec.model_dump(mode="json"),
            "issues": [issue.__dict__ for issue in result.issues],
            "source_artifact_sha256": result.source_artifact_sha256,
        }
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/export/matlab", response_class=PlainTextResponse)
def export_project_matlab_fis(session_id: UUID) -> str:
    try:
        session = service.get(session_id)
        return export_matlab_fis(load_fis(session.project.root))
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/canonical.json", response_class=PlainTextResponse)
def get_canonical_fis_json(session_id: UUID) -> str:
    try:
        spec = load_fis(service.get(session_id).project.root)
        return spec.model_dump_json(indent=2)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error


@app.get("/api/projects/{session_id}/fis/canonical.yaml", response_class=PlainTextResponse)
def get_canonical_fis_yaml(session_id: UUID) -> str:
    try:
        spec = load_fis(service.get(session_id).project.root)
        return yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error


@app.get("/api/projects/{session_id}/fis/revisions", response_model=list[FISSpec])
def get_project_fis_revisions(session_id: UUID) -> list[FISSpec]:
    try:
        session = service.get(session_id)
        return list_fis_revisions(session.project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/save", response_model=FISSpec)
def save_project_fis(request: SaveFISRequest) -> FISSpec:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot modify a FIS.")
        return persist_fis(session.project.root, request.spec)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error




@app.post("/api/projects/fis/expert-correction", response_model=ExpertCorrectionResult, status_code=201)
def create_project_expert_correction(request: ExpertCorrectionRequest) -> ExpertCorrectionResult:
    from ruflex.application.expert_correction import ExpertCorrectionError, refit_sugeno_consequents

    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist expert correction.")
        return refit_sugeno_consequents(
            session.project.root,
            locked_rule_ids=request.locked_rule_ids,
            seed=request.seed,
            validation_fraction=request.validation_fraction,
            test_fraction=request.test_fraction,
            source_explanation_id=request.source_explanation_id,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except (ExpertCorrectionError, FISError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/expert-correction/latest", response_model=ExpertCorrectionRevision)
def get_latest_project_expert_correction(session_id: UUID) -> ExpertCorrectionRevision:
    from ruflex.application.expert_correction import ExpertCorrectionError, load_latest_expert_correction

    try:
        return load_latest_expert_correction(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No expert correction exists in this project.") from error
    except (ExpertCorrectionError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/expert-correction/{correction_id}", response_model=ExpertCorrectionRevision)
def get_project_expert_correction(session_id: UUID, correction_id: UUID) -> ExpertCorrectionRevision:
    from ruflex.application.expert_correction import ExpertCorrectionError, load_expert_correction

    try:
        return load_expert_correction(service.get(session_id).project.root, correction_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Expert correction not found: {correction_id}") from error
    except (ExpertCorrectionError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/fis/trace/latest", response_model=FISEvaluation)
def get_latest_project_fis_trace(session_id: UUID) -> FISEvaluation:
    try:
        session = service.get(session_id)
        return load_latest_trace(session.project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No FIS trace artifact exists in this project.") from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/evaluate", response_model=FISEvaluationResponse)
def evaluate_project_fis(request: EvaluateFISRequest) -> FISEvaluationResponse:
    try:
        session = service.get(request.session_id)
        evaluation = evaluate_fis(load_fis(session.project.root), request.inputs)
        trace_ref = None
        if request.persist_trace:
            if session.project.read_only:
                raise ProjectReadOnlyError("Project was opened read-only and cannot persist a trace artifact.")
            trace_ref = save_trace_artifact(session.project.root, evaluation)
        return FISEvaluationResponse(
            evaluation=evaluation,
            trace_artifact_sha256=None if trace_ref is None else trace_ref.sha256,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active FIS exists in this project.") from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/response-surface", response_model=ResponseSurface)
def preview_project_fis_response_surface(request: ResponseSurfaceRequest) -> ResponseSurface:
    try:
        session = service.get(request.session_id)
        # The request carries the currently edited canonical FIS, so the surface
        # refreshes before an explicit save without creating a visual-only model.
        del session
        return evaluate_response_surface(
            request.spec, x_variable=request.x_variable, y_variable=request.y_variable,
            fixed_inputs=request.fixed_inputs, resolution=request.resolution,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/fis/diagnostics", response_model=list[dict[str, object]])
def diagnose_project_fis(request: SaveFISRequest) -> list[dict[str, object]]:
    try:
        service.get(request.session_id)
        return diagnose_fis(request.spec)
    except ProjectError as error:
        raise _project_error(error) from error
    except (FISError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class ExpertBoundRequest(BaseModel):
    request_id: UUID | None = None
    rules: tuple[ExpertBound, ...] = Field(min_length=1, max_length=100)
    parent_revision_id: UUID | None = None


class ExpertPredictionRequest(BaseModel):
    request_id: UUID | None = None
    revision_id: UUID | None = None
    inputs: dict[str, FiniteFloat]


class ExpertInferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision_id: UUID | None
    inputs: dict[str, FiniteFloat]


class ExpertInferenceResponse(BaseModel):
    source_run_id: UUID
    revision_id: UUID | None
    model_sha256: str
    inputs: dict[str, FiniteFloat]
    base_prediction: FiniteFloat
    final_prediction: FiniteFloat
    matched_rule_ids: tuple[UUID, ...]


class ExpertFineTuneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID | None = None
    revision_id: UUID | None
    epochs: int = Field(strict=True, ge=1, le=100)
    config: ExpertFineTuneConfig | None = None


class ExpertHistoryResponse(BaseModel):
    revisions: list[ExpertModelRevision]
    predictions: list[ExpertPrediction]


class ExpertCSVRequest(BaseModel):
    request_id: UUID | None = None
    revision_id: UUID | None = None
    csv_text: str = Field(max_length=2 * 1024 * 1024)


class ExpertValidationRequest(BaseModel):
    request_id: UUID | None = None
    revision_id: UUID


class ExpertPackageRequest(BaseModel):
    zip_base64: str = Field(max_length=28 * 1024 * 1024)


def _expert_project(session_id: UUID, *, writable: bool = True) -> Path:
    session = service.get(session_id)
    if writable and session.project.read_only:
        raise ProjectReadOnlyError("A writable project is required to save expert evidence.")
    return session.project.root


def _expert_error(error: Exception) -> HTTPException:
    from ruflex.application.expert_requests import ExpertRequestConflict
    if isinstance(error, ExpertRequestConflict):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, ProjectError):
        return _project_error(error)
    if isinstance(error, FileNotFoundError):
        return HTTPException(status_code=404, detail="The expert revision or source run was not found.")
    return HTTPException(status_code=422, detail=str(error))


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules", response_model=ExpertHistoryResponse)
def load_expert_rules(session_id: UUID, run_id: UUID) -> ExpertHistoryResponse:
    from ruflex.application.strict_expert_rules import expert_history

    try:
        return ExpertHistoryResponse(**expert_history(_expert_project(session_id, writable=False), run_id))
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules", response_model=ExpertModelRevision, status_code=201)
def create_expert_rules(session_id: UUID, run_id: UUID, request: ExpertBoundRequest) -> ExpertModelRevision:
    from ruflex.application.strict_expert_rules import save_expert_bounds

    try:
        root = _expert_project(session_id)
        if request.request_id is None:
            return save_expert_bounds(root, run_id, request.rules, request.parent_revision_id)
        from uuid import uuid5
        from ruflex.application.expert_requests import execute_expert_request
        rules = tuple(rule if "rule_id" in rule.model_fields_set else rule.model_copy(
            update={"rule_id": uuid5(request.request_id, f"rule:{index}")})
            for index, rule in enumerate(request.rules))
        payload = {"rules": [rule.model_dump(mode="json") for rule in rules],
                   "parent_revision_id": str(request.parent_revision_id) if request.parent_revision_id else None}
        return execute_expert_request(root, run_id, request.request_id, "save", payload, ExpertModelRevision,
            lambda output: save_expert_bounds(root, run_id, rules, request.parent_revision_id, output_id=output))
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/predict", response_model=ExpertPrediction, status_code=201)
def save_expert_prediction(session_id: UUID, run_id: UUID, request: ExpertPredictionRequest) -> ExpertPrediction:
    from ruflex.application.strict_expert_rules import predict_expert

    try:
        root = _expert_project(session_id)
        if request.request_id is None:
            return predict_expert(root, run_id, request.revision_id, request.inputs)
        from ruflex.application.expert_requests import execute_expert_request
        return execute_expert_request(root, run_id, request.request_id, "predict",
            request.model_dump(mode="json", exclude={"request_id"}), ExpertPrediction,
            lambda output: predict_expert(root, run_id, request.revision_id, request.inputs, output_id=output))
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/inference", response_model=ExpertInferenceResponse)
def infer_expert_prediction(session_id: UUID, run_id: UUID, request: ExpertInferenceRequest) -> ExpertInferenceResponse:
    """Exact persisted-model inference without saving a prediction or fitting."""
    from ruflex.application.strict_expert_rules import predict_expert_matrix

    try:
        root = _expert_project(session_id, writable=False)
        result = predict_expert_matrix(root, run_id, request.revision_id, [request.inputs])
        return ExpertInferenceResponse(source_run_id=run_id, revision_id=request.revision_id,
            model_sha256=result.model_sha256, inputs=request.inputs, base_prediction=result.base_predictions[0],
            final_prediction=result.final_predictions[0], matched_rule_ids=result.matched_rule_ids[0])
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/fine-tune", response_model=ExpertModelRevision, status_code=201)
def tune_expert_model(session_id: UUID, run_id: UUID, request: ExpertFineTuneRequest) -> ExpertModelRevision:
    from ruflex.application.strict_expert_rules import (
        fine_tune_expert, _source, _effective_fine_tune_config, _root_fine_tune_binding,
    )

    try:
        root = _expert_project(session_id)
        run = _source(root, run_id)
        config = _effective_fine_tune_config(run, request.config)
        root_binding = _root_fine_tune_binding(run) if request.revision_id is None else None
        if request.request_id is None:
            return fine_tune_expert(root, run_id, request.revision_id, request.epochs, config=config,
                                    expected_root_binding=root_binding)
        from ruflex.application.expert_requests import execute_expert_request
        legacy = request.model_dump(mode="json", exclude={"request_id", "config"})
        payload = {**legacy, "config": config.model_dump(mode="json")}
        if root_binding is not None:
            payload["root_binding"] = root_binding
        return execute_expert_request(root, run_id, request.request_id, "fine-tune",
            payload, ExpertModelRevision,
            lambda output: fine_tune_expert(root, run_id, request.revision_id, request.epochs,
                                            output_id=output, config=config, expected_root_binding=root_binding),
            legacy_fine_tune_payload=legacy if request.config is None and request.revision_id is not None else None)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/jobs", response_model=Job, status_code=201)
def start_expert_fine_tuning_job(session_id: UUID, run_id: UUID, request: ExpertFineTuneRequest) -> Job:
    from ruflex.application.expert_jobs import start_expert_job
    from uuid import uuid4
    try:
        return start_expert_job(_expert_project(session_id), run_id, request.revision_id,
                                request.epochs, request.request_id or uuid4(), config=request.config)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/jobs/{job_id}", response_model=Job)
def get_expert_fine_tuning_job(session_id: UUID, run_id: UUID, job_id: UUID) -> Job:
    from ruflex.application.expert_jobs import get_expert_job
    try:
        return get_expert_job(_expert_project(session_id, writable=False), run_id, job_id)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/jobs/{job_id}/{action}", response_model=Job)
def control_expert_fine_tuning_job(session_id: UUID, run_id: UUID, job_id: UUID, action: str) -> Job:
    from ruflex.application.expert_jobs import cancel_expert_job, resume_expert_job
    try:
        root = _expert_project(session_id)
        if action == "cancel":
            return cancel_expert_job(root, run_id, job_id)
        if action == "resume":
            return resume_expert_job(root, run_id, job_id)
        raise ValueError("Unknown expert job action.")
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/batches", status_code=201)
def create_expert_csv_batch(session_id: UUID, run_id: UUID, request: ExpertCSVRequest):
    from ruflex.application.expert_batches import predict_csv
    from ruflex.application.expert_requests import execute_expert_request
    from ruflex.domain.expert_batch import ExpertBatch
    from uuid import uuid4
    try:
        root = _expert_project(session_id)
        return execute_expert_request(root, run_id, request.request_id or uuid4(), 'csv',
            request.model_dump(mode='json', exclude={'request_id'}), ExpertBatch,
            lambda output: predict_csv(root, run_id, request.revision_id, request.csv_text, output_id=output))
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/validation", status_code=201)
def create_expert_validation(session_id: UUID, run_id: UUID, request: ExpertValidationRequest):
    from ruflex.application.expert_batches import evaluate_expert_validation
    from ruflex.application.expert_requests import execute_expert_request
    from ruflex.domain.expert_batch import ExpertBatch
    from uuid import uuid4
    try:
        root = _expert_project(session_id)
        return execute_expert_request(root, run_id, request.request_id or uuid4(), 'validation',
            request.model_dump(mode='json', exclude={'request_id'}), ExpertBatch,
            lambda output: evaluate_expert_validation(root, run_id, request.revision_id, output_id=output))
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/batches")
def list_expert_batches(session_id: UUID, run_id: UUID):
    from ruflex.application.expert_batches import load_expert_batch
    from ruflex.application.strict_expert_rules import _root
    try:
        root = _expert_project(session_id, writable=False)
        return sorted([load_expert_batch(root, run_id, UUID(path.stem))
                       for path in (_root(root, run_id) / 'batches').glob('*.json')],
                      key=lambda item: (item.created_at, str(item.batch_id)), reverse=True)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/batches/{batch_id}/csv")
def download_expert_batch_csv(session_id: UUID, run_id: UUID, batch_id: UUID):
    from ruflex.application.expert_batches import load_expert_batch, expert_batch_csv
    from ruflex.application.strict_expert_rules import _source
    try:
        root = _expert_project(session_id, writable=False)
        return Response(expert_batch_csv(load_expert_batch(root, run_id, batch_id),
                                        _source(root, run_id).feature_columns), media_type='text/csv',
                        headers={'Content-Disposition': f'attachment; filename="expert-{batch_id}.csv"'})
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/packages/{revision_id}")
def download_expert_package(session_id: UUID, run_id: UUID, revision_id: UUID):
    from ruflex.application.expert_package import export_expert_package
    try:
        content = export_expert_package(_expert_project(session_id, writable=False), run_id, revision_id)
        return Response(content, media_type='application/zip',
                        headers={'Content-Disposition': f'attachment; filename="expert-version-{revision_id}.zip"'})
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/expert-rules/verify-package")
def inspect_expert_package(session_id: UUID, request: ExpertPackageRequest):
    import base64
    import binascii
    from ruflex.application.expert_package import verify_expert_package
    try:
        _expert_project(session_id, writable=False)
        return verify_expert_package(base64.b64decode(request.zip_base64, validate=True))
    except (ProjectError, OSError, ValueError, RuntimeError, KeyError, TypeError, binascii.Error) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/native-parameters/commit",
          response_model=ExpertModelRevision, status_code=201)
def commit_native_parameters(session_id: UUID, run_id: UUID, request: NativeCommitRequest):
    import sqlite3
    from ruflex.application.native_parameter_commit import commit_parameters
    try:
        return commit_parameters(_expert_project(session_id), run_id, request)
    except FileNotFoundError as error:
        raise _expert_error(error) from error
    except (OSError, sqlite3.OperationalError) as error:
        raise HTTPException(503, detail="Сохранение прервано. Восстановите тот же запрос.") from error
    except (ProjectError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/native-parameters/spec")
def get_native_parameter_spec(session_id: UUID, run_id: UUID, request: NativeSelection):
    from ruflex.application.native_parameter_preview import parameter_spec
    try:
        return parameter_spec(_expert_project(session_id, writable=False), run_id, request.revision_id)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/{run_id}/expert-rules/native-parameters/preview")
def preview_native_parameters(session_id: UUID, run_id: UUID, request: NativePreviewRequest):
    from ruflex.application.native_parameter_preview import InexactScalar, preview_parameters
    try:
        return preview_parameters(_expert_project(session_id, writable=False), run_id, request)
    except InexactScalar as error:
        raise HTTPException(422, detail={"message": str(error), "suggestion": error.suggestion}) from error
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/native-rules")
def get_native_trained_rules(session_id: UUID, run_id: UUID, revision_id: UUID | None = None):
    from ruflex.application.native_rule_inspection import inspect_native_rules
    try:
        return inspect_native_rules(_expert_project(session_id, writable=False), run_id, revision_id)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/native-parameter-changes/{revision_id}")
def get_native_parameter_changes(session_id: UUID, run_id: UUID, revision_id: UUID):
    from ruflex.application.native_rule_inspection import compare_native_parameters
    try:
        return compare_native_parameters(_expert_project(session_id, writable=False), run_id, revision_id)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/{run_id}/expert-rules/compare", response_model=ExpertRevisionComparison)
def get_expert_revision_comparison(session_id: UUID, run_id: UUID, baseline_id: UUID, candidate_id: UUID):
    from ruflex.application.expert_comparison import compare_expert_revisions
    try:
        return compare_expert_revisions(_expert_project(session_id, writable=False), run_id, baseline_id, candidate_id)
    except (ProjectError, OSError, ValueError, RuntimeError) as error:
        raise _expert_error(error) from error


def _initialization_session(session_id: UUID, writable=False):
    session = service.get(session_id)
    if writable and session.project.read_only:
        raise ProjectReadOnlyError("Проект открыт только для чтения.")
    return session.project


@app.post("/api/projects/{session_id}/training/initializations/catalog")
def initial_parameters_catalog(session_id: UUID, settings: InitializationSettings):
    from ruflex.application.native_initialization import catalog
    try:
        project = _initialization_session(session_id)
        return catalog(project.root, project.id, settings)
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


def _initialization_draft(session_id, request, save):
    from ruflex.application.native_initialization import draft_initialization
    from ruflex.application.native_parameter_preview import InexactScalar
    try:
        project = _initialization_session(session_id, writable=save)
        return draft_initialization(project.root, project.id, request, save=save)
    except InexactScalar as error:
        raise HTTPException(422, detail={"message": str(error), "suggestion": error.suggestion}) from error
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/initializations/preview")
def preview_initial_parameters(session_id: UUID, request: InitializationDraft):
    return _initialization_draft(session_id, request, False)


@app.post("/api/projects/{session_id}/training/initializations/commit", status_code=201)
def commit_initial_parameters(session_id: UUID, request: InitializationDraft):
    return _initialization_draft(session_id, request, True)


@app.post("/api/projects/{session_id}/training/initializations/saved")
def list_initial_parameters(session_id: UUID, settings: InitializationSettings):
    from ruflex.application.native_initialization import saved_initializations
    try:
        project = _initialization_session(session_id)
        return saved_initializations(project.root, project.id, settings)
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/initializations/artifacts/{digest}")
def get_initial_parameters(session_id: UUID, digest: str):
    from ruflex.application.native_initialization import initialization_receipt
    try:
        project = _initialization_session(session_id)
        return initialization_receipt(project.root, project.id, digest)
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/initializations/fit", status_code=202)
def start_initialized_fit(session_id: UUID, request: InitializedFit):
    from ruflex.application.native_initialization_jobs import submit_fit, reserve_fit
    try:
        project = _initialization_session(session_id, writable=True)
        job = reserve_fit(project.root, project.id, request)
        if job.status == "queued":
            submit_fit(project.root, project.id, job.job_id)
        return job
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.get("/api/projects/{session_id}/training/initializations/jobs/{job_id}")
def get_initialized_fit(session_id: UUID, job_id: UUID):
    from ruflex.application.native_initialization_jobs import get_job
    try:
        project = _initialization_session(session_id)
        return get_job(project.root, project.id, job_id)
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/{session_id}/training/initializations/jobs/{job_id}/cancel")
def cancel_initialized_fit(session_id: UUID, job_id: UUID):
    from ruflex.application.native_initialization_jobs import cancel_fit
    try:
        project = _initialization_session(session_id, writable=True)
        return cancel_fit(project.root, project.id, job_id)
    except (ProjectError, ValueError, RuntimeError, OSError) as error:
        raise _expert_error(error) from error


@app.post("/api/projects/training/run", response_model=TrainingRun, status_code=201)
def run_training(request: TrainModelRequest) -> TrainingRun:
    from ruflex.application.training import TrainingError, train_model

    try:
        session = service.get(request.session_id)
        _require_trainable_model(request.model_kind, request.adapter_key)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot start a training run.")
        return train_model(
            session.project.root, model_kind=request.model_kind, adapter_key=request.adapter_key, seed=request.seed, split_seed=request.split_seed, training_seed=request.training_seed,
            normalization=request.normalization,
            max_epochs=request.max_epochs, learning_rate=request.learning_rate,
            batch_size=request.batch_size, patience=request.patience,
            validation_fraction=request.validation_fraction, test_fraction=request.test_fraction,
            split_contract_id=(None if request.split_contract_id is None else str(request.split_contract_id)),
            rigor_profile=request.rigor_profile,
            max_rules=request.max_rules,
            **({"membership_kind": request.membership_kind} if request.model_kind == "flat_neuro_fuzzy" else {}),
            n_estimators=request.n_estimators, max_depth=request.max_depth,
            hidden_units=request.hidden_units,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=422, detail="Confirm a DatasetContract before training.") from error
    except RuntimeErrorBase as error:
        raise _runtime_error(error) from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Training persistence failed; verify run history before retrying.") from error


def _alpha_verified_run(root, run):
    if os.environ.get("RUFLEX_WINDOWS_ALPHA") == "1":
        from ruflex.application.training import verify_training_model_artifact
        if not verify_training_model_artifact(root, run):
            raise HTTPException(422, detail={"code": "ARTIFACT_MISSING", "message": "Модель отсутствует или повреждена. Откройте резервную копию проекта."})
    return run


@app.get("/api/projects/{session_id}/training/latest", response_model=TrainingRun)
def get_latest_training(session_id: UUID) -> TrainingRun:
    from ruflex.application.training import TrainingError, load_latest_training_run

    try:
        session = service.get(session_id)
        return _alpha_verified_run(session.project.root, load_latest_training_run(session.project.root))
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No completed training run exists in this project.") from error
    except (TrainingError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/training/runs", response_model=list[TrainingRun])
def get_training_runs(session_id: UUID) -> list[TrainingRun]:
    from ruflex.application.training import list_training_runs
    try:
        root = service.get(session_id).project.root
        return [_alpha_verified_run(root, run) for run in list_training_runs(root)]
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/training/runs/{run_id}", response_model=TrainingRun)
def get_training_run(session_id: UUID, run_id: UUID) -> TrainingRun:
    from ruflex.application.training import load_training_run
    try:
        root = service.get(session_id).project.root
        return _alpha_verified_run(root, load_training_run(root, run_id))
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}") from error


@app.get("/api/projects/{session_id}/training/runs/{run_id}/capabilities", response_model=RunCapabilityNegotiation)
def get_training_run_capabilities(session_id: UUID, run_id: UUID) -> RunCapabilityNegotiation:
    """Negotiate native evidence routes against one persisted model artifact."""

    from ruflex.application.training import load_training_run

    try:
        session = service.get(session_id)
        return negotiate_run_capabilities(load_training_run(session.project.root, run_id))
    except ProjectError as error:
        raise _project_error(error) from error
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}") from error


@app.post("/api/projects/external-predictions", response_model=ExternalPredictionReceipt, status_code=201)
def create_external_prediction(request: ExternalPredictionRequest) -> ExternalPredictionReceipt:
    import csv
    import pickle
    from openpyxl.utils.exceptions import InvalidFileException
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist external predictions.")
        raw, fmt, media_type = _decode_dataset_upload(request.filename, request.content_base64)
        return run_external_prediction(session.project.root, run_id=request.run_id, raw=raw,
                                       filename=request.filename, source_format=fmt, media_type=media_type)
    except ProjectError as error:
        raise _project_error(error) from error
    except RuntimeErrorBase as error:
        raise _runtime_error(error) from error
    except (ValueError, TypeError, KeyError, IndexError, OSError, csv.Error, pickle.UnpicklingError,
            InvalidFileException, zipfile.BadZipFile, ArtifactIntegrityError, RuntimeError, AttributeError, OverflowError) as error:
        raise HTTPException(status_code=422, detail=f"External prediction unavailable: {error}") from error


@app.get("/api/projects/{session_id}/external-predictions", response_model=list[ExternalPredictionSummary])
def external_prediction_history(session_id: UUID) -> list[ExternalPredictionSummary]:
    try:
        return list_external_predictions(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError, ArtifactIntegrityError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/external-predictions/{digest}", response_model=ExternalPredictionReceipt)
def get_external_prediction(session_id: UUID, digest: str) -> ExternalPredictionReceipt:
    try:
        return load_external_prediction(service.get(session_id).project.root, digest)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError, ArtifactIntegrityError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/external-predictions/{digest}/csv")
def download_external_prediction(session_id: UUID, digest: str) -> Response:
    receipt = get_external_prediction(session_id, digest)
    return Response(content=external_prediction_csv(receipt), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="external-prediction-{receipt.result.prediction_id}.csv"'})


@app.post("/api/projects/training/tree-path", response_model=TreePathEvidence, status_code=201)
def create_tree_path_trace(request: TreePathTraceRequest) -> TreePathEvidence:
    from ruflex.application.training import TrainingError, trace_decision_tree
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist evidence.")
        return trace_decision_tree(session.project.root, request.run_id, request.sample)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/tree-path/latest", response_model=TreePathEvidence)
def get_latest_tree_path_trace(session_id: UUID) -> TreePathEvidence:
    from ruflex.application.training import load_latest_tree_path
    try:
        return load_latest_tree_path(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted exact tree path exists in this project.") from error


@app.get("/api/projects/{session_id}/evidence/tree-path/{evidence_id}", response_model=TreePathEvidence)
def get_tree_path_trace(session_id: UUID, evidence_id: UUID) -> TreePathEvidence:
    from ruflex.application.training import load_tree_path
    try:
        return load_tree_path(service.get(session_id).project.root, evidence_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Tree evidence not found: {evidence_id}") from error


@app.post("/api/projects/evidence/explanations", response_model=ExplanationContract, status_code=201)
def create_posthoc_explanation(request: CreatePosthocExplanationRequest) -> ExplanationContract:
    from ruflex.application.evidence import EvidenceError, create_runtime_explanation

    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an explanation.")
        return create_runtime_explanation(session.project.root, explainer_key=request.method, run_id=request.run_id, sample=request.sample)
    except ProjectError as error:
        raise _project_error(error) from error
    except (EvidenceError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/evidence/explanation-jobs", response_model=Job, status_code=202)
def start_posthoc_explanation_job(request: CreatePosthocExplanationRequest) -> Job:
    """Queue a persisted explanation operation without hiding its execution state."""
    from ruflex.application.evidence_jobs import EvidenceJobError, start_explanation_generation_job

    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an explanation job.")
        return start_explanation_generation_job(
            session.project.root, run_id=request.run_id, sample=request.sample, method=request.method,
            execution_backend_key=request.execution_backend_key,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except (EvidenceJobError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanation-jobs/{job_id}", response_model=Job)
def get_posthoc_explanation_job(session_id: UUID, job_id: UUID) -> Job:
    from ruflex.application.evidence_jobs import get_evidence_job
    try:
        return get_evidence_job(service.get(session_id).project.root, job_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Explanation job or output not found: {job_id}") from error
    except (ValueError, OSError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanation-jobs", response_model=list[Job])
def list_posthoc_explanation_jobs(session_id: UUID) -> list[Job]:
    from ruflex.application.evidence_jobs import list_explanation_jobs
    try:
        return list_explanation_jobs(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ValueError, OSError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/{session_id}/evidence/jobs/{job_id}/cancel", response_model=Job)
def cancel_persisted_evidence_job(session_id: UUID, job_id: UUID) -> Job:
    from ruflex.application.jobs import JobStateError, cancel_queued_job
    try:
        session = service.get(session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot cancel a persisted job.")
        return cancel_queued_job(session.project.root, job_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Evidence job not found: {job_id}") from error
    except JobStateError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/projects/evidence/explanation-check-jobs", response_model=Job, status_code=202)
def start_posthoc_explanation_check_job(request: CheckExplanationRequest) -> Job:
    from ruflex.application.evidence_jobs import EvidenceJobError, start_explanation_check_job
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an explanation-check job.")
        return start_explanation_check_job(session.project.root, explanation_id=request.explanation_id, validator_key=request.validator_key, execution_backend_key=request.execution_backend_key)
    except ProjectError as error:
        raise _project_error(error) from error
    except (EvidenceJobError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/evidence/explanations/occlusion", response_model=ExplanationContract, status_code=201)
def create_posthoc_occlusion_explanation(request: CreateOcclusionExplanationRequest) -> ExplanationContract:
    from ruflex.application.evidence import EvidenceError, create_runtime_explanation

    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an explanation.")
        return create_runtime_explanation(session.project.root, explainer_key="occlusion", run_id=request.run_id, sample=request.sample)
    except ProjectError as error:
        raise _project_error(error) from error
    except (EvidenceError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanations/latest", response_model=ExplanationContract)
def get_latest_posthoc_explanation(session_id: UUID) -> ExplanationContract:
    from ruflex.application.evidence import EvidenceError, load_latest_explanation

    try:
        return load_latest_explanation(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted post-hoc explanation exists in this project.") from error
    except (EvidenceError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanations", response_model=list[ExplanationContract])
def list_explanations_route(session_id: UUID) -> list[ExplanationContract]:
    from ruflex.application.reproducibility import list_explanations
    try:
        return list_explanations(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/evidence/explanations/{explanation_id}", response_model=ExplanationContract)
def get_posthoc_explanation(session_id: UUID, explanation_id: UUID) -> ExplanationContract:
    from ruflex.application.evidence import load_explanation
    try:
        return load_explanation(service.get(session_id).project.root, explanation_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Explanation not found: {explanation_id}") from error


@app.post("/api/projects/evidence/explanation-checks", response_model=ExplanationCheck, status_code=201)
def create_posthoc_explanation_check(request: CheckExplanationRequest) -> ExplanationCheck:
    from ruflex.application.evidence import EvidenceError, check_explanation

    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an explanation check.")
        return check_explanation(session.project.root, request.explanation_id, validator_key=request.validator_key)
    except ProjectError as error:
        raise _project_error(error) from error
    except (EvidenceError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanation-checks/latest", response_model=ExplanationCheck)
def get_latest_posthoc_explanation_check(session_id: UUID) -> ExplanationCheck:
    from ruflex.application.evidence import EvidenceError, load_latest_explanation_check

    try:
        return load_latest_explanation_check(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted explanation check exists in this project.") from error
    except (EvidenceError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanation-checks/{check_id}", response_model=ExplanationCheck)
def get_explanation_check(session_id: UUID, check_id: UUID) -> ExplanationCheck:
    from ruflex.application.evidence import load_explanation_check
    try:
        return load_explanation_check(service.get(session_id).project.root, check_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Explanation check not found: {check_id}") from error


@app.post("/api/projects/evidence/explanation-reproducibility", response_model=ExplanationReproducibilityAnalysis, status_code=201)
def create_explanation_reproducibility_route(request: CreateExplanationReproducibilityRequest) -> ExplanationReproducibilityAnalysis:
    from ruflex.application.reproducibility import ReproducibilityError, create_explanation_reproducibility
    try:
        session=service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist explanation reproducibility evidence.")
        return create_explanation_reproducibility(session.project.root, request.explanation_ids)
    except ProjectError as error:
        raise _project_error(error) from error
    except (ReproducibilityError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/explanation-reproducibility/latest", response_model=ExplanationReproducibilityAnalysis)
def get_latest_explanation_reproducibility(session_id: UUID) -> ExplanationReproducibilityAnalysis:
    from ruflex.application.reproducibility import load_latest_explanation_reproducibility
    try:
        return load_latest_explanation_reproducibility(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted explanation reproducibility analysis exists in this project.") from error


@app.get("/api/projects/{session_id}/evidence/explanation-reproducibility/{analysis_id}", response_model=ExplanationReproducibilityAnalysis)
def get_explanation_reproducibility_route(session_id: UUID, analysis_id: UUID) -> ExplanationReproducibilityAnalysis:
    from ruflex.application.reproducibility import load_explanation_reproducibility
    try: return load_explanation_reproducibility(service.get(session_id).project.root, analysis_id)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail=f"Explanation reproducibility analysis not found: {analysis_id}") from error

@app.post("/api/projects/evidence/exhaustive-lab", response_model=ExhaustiveLabResult, status_code=201)
def run_exhaustive_lab_route(request: RunExhaustiveLabRequest) -> ExhaustiveLabResult:
    from ruflex.application.exhaustive import ExhaustiveLabError, run_fis_grid_exhaustive, run_tree_exhaustive
    try:
        session=service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot persist Exhaustive Lab evidence.")
        if request.kind == "decision_tree_structure":
            if request.run_id is None: raise ExhaustiveLabError("A Decision Tree run is required.")
            return run_tree_exhaustive(session.project.root, request.run_id)
        return run_fis_grid_exhaustive(session.project.root, request.grid_points, request.max_states)
    except ProjectError as error: raise _project_error(error) from error
    except (ExhaustiveLabError, FileNotFoundError, ValueError, OSError) as error: raise HTTPException(status_code=422, detail=str(error)) from error

@app.get("/api/projects/{session_id}/evidence/exhaustive-lab/fis-grid-estimate")
def estimate_exhaustive_fis_grid(session_id: UUID, grid_points: int = 3, max_states: int = 10_000) -> dict:
    from ruflex.application.exhaustive import ExhaustiveLabError, estimate_fis_grid_states
    try:
        estimate = estimate_fis_grid_states(service.get(session_id).project.root, grid_points)
        return {"grid_points": grid_points, "state_estimate": estimate, "max_states": max_states, "allowed": estimate <= max_states}
    except ProjectError as error: raise _project_error(error) from error
    except (ExhaustiveLabError, FileNotFoundError, ValueError) as error: raise HTTPException(status_code=422, detail=str(error)) from error

@app.get("/api/projects/{session_id}/evidence/exhaustive-lab/latest", response_model=ExhaustiveLabResult)
def get_latest_exhaustive_lab(session_id: UUID) -> ExhaustiveLabResult:
    from ruflex.application.exhaustive import load_latest_exhaustive
    try: return load_latest_exhaustive(service.get(session_id).project.root)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail="No persisted Exhaustive Lab result exists in this project.") from error


@app.get("/api/projects/{session_id}/evidence/exhaustive-lab/{result_id}", response_model=ExhaustiveLabResult)
def get_exhaustive_lab_result_route(session_id: UUID, result_id: UUID) -> ExhaustiveLabResult:
    from ruflex.application.exhaustive import load_exhaustive_result
    try: return load_exhaustive_result(service.get(session_id).project.root, result_id)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail=f"Exhaustive Lab result not found: {result_id}") from error

@app.post("/api/projects/evidence/assurance-cases", response_model=AssuranceCase, status_code=201)
def create_assurance_case_route(request: SessionRequest) -> AssuranceCase:
    from ruflex.application.assurance import create_assurance_case
    try:
        session=service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot persist an AssuranceCase.")
        return create_assurance_case(session.project.root)
    except ProjectError as error: raise _project_error(error) from error


@app.post("/api/projects/evidence/assurance-jobs", response_model=Job, status_code=202)
def start_assurance_case_job_route(request: StartEvidenceJobRequest) -> Job:
    from ruflex.application.evidence_jobs import EvidenceJobError, start_assurance_case_job
    try:
        session = service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot persist an AssuranceCase job.")
        return start_assurance_case_job(session.project.root, execution_backend_key=request.execution_backend_key)
    except ProjectError as error: raise _project_error(error) from error
    except (EvidenceJobError, ValueError) as error: raise HTTPException(status_code=422, detail=str(error)) from error

@app.get("/api/projects/{session_id}/evidence/assurance-cases/latest", response_model=AssuranceCase)
def get_latest_assurance_case(session_id: UUID) -> AssuranceCase:
    from ruflex.application.assurance import load_latest_assurance_case
    try: return load_latest_assurance_case(service.get(session_id).project.root)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail="No persisted AssuranceCase exists in this project.") from error


@app.get("/api/projects/{session_id}/evidence/assurance-cases/{assurance_id}", response_model=AssuranceCase)
def get_assurance_case_route(session_id: UUID, assurance_id: UUID) -> AssuranceCase:
    from ruflex.application.assurance import load_assurance_case
    try: return load_assurance_case(service.get(session_id).project.root, assurance_id)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail=f"AssuranceCase not found: {assurance_id}") from error

@app.post("/api/projects/evidence/verification-bundles", response_model=dict, status_code=201)
def export_verification_bundle_route(request: SessionRequest) -> dict:
    from ruflex.application.verification_bundle import export_verification_bundle
    try:
        session=service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot export a VerificationBundle.")
        return export_verification_bundle(session.project.root)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=422, detail="Build an AssuranceCase before exporting a VerificationBundle.") from error


@app.get("/api/projects/{session_id}/evidence/verification-bundles/{bundle_id}", response_model=VerificationBundle)
def get_verification_bundle_route(session_id: UUID, bundle_id: UUID) -> VerificationBundle:
    from ruflex.application.verification_bundle import load_verification_bundle_record
    try: return load_verification_bundle_record(service.get(session_id).project.root, str(bundle_id))
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail=f"VerificationBundle not found: {bundle_id}") from error


@app.get("/api/projects/{session_id}/evidence/verification-bundles/{bundle_id}/download")
def download_verification_bundle_route(session_id: UUID, bundle_id: UUID) -> Response:
    from ruflex.application.verification_bundle import load_verified_verification_bundle_bytes
    try:
        payload = load_verified_verification_bundle_bytes(service.get(session_id).project.root, str(bundle_id))
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail=f"VerificationBundle not found: {bundle_id}") from error
    except (ValidationError, ValueError, OSError) as error: raise HTTPException(status_code=409, detail=f"VerificationBundle cannot be downloaded: {error}") from error
    return Response(content=payload, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="ruflex-verification-bundle-{bundle_id}.zip"'})


@app.post("/api/projects/evidence/verification-bundle-jobs", response_model=Job, status_code=202)
def start_verification_bundle_export_job_route(request: StartEvidenceJobRequest) -> Job:
    from ruflex.application.evidence_jobs import EvidenceJobError, start_verification_bundle_export_job
    try:
        session = service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot persist a VerificationBundle job.")
        return start_verification_bundle_export_job(session.project.root, execution_backend_key=request.execution_backend_key)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=422, detail="Build an AssuranceCase before exporting a VerificationBundle.") from error
    except (EvidenceJobError, ValueError) as error: raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/verification-bundles/validate", response_model=VerificationBundleValidation)
def validate_verification_bundle_route(request: ValidateVerificationBundleRequest) -> VerificationBundleValidation:
    """Inspect an exported or freshly extracted declarative evidence bundle."""
    from ruflex.application.verification_bundle import validate_verification_bundle
    return validate_verification_bundle(request.path)


@app.post("/api/projects/evidence/behavior-specs", response_model=BehaviorSpec, status_code=201)
def create_behavior_spec_route(request: CreateBehaviorSpecRequest) -> BehaviorSpec:
    from ruflex.application.behavior import BehaviorSpecError, create_behavior_spec
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist a BehaviorSpec.")
        return create_behavior_spec(session.project.root, request.model_dump())
    except ProjectError as error:
        raise _project_error(error) from error
    except (BehaviorSpecError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/evidence/behavior-specs/run", response_model=BehaviorSpecResult, status_code=201)
def run_behavior_spec_route(request: RunBehaviorSpecRequest) -> BehaviorSpecResult:
    from ruflex.application.behavior import BehaviorSpecError, run_behavior_spec
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist BehaviorSpec evidence.")
        return run_behavior_spec(session.project.root, request.spec_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (BehaviorSpecError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/behavior-specs/latest", response_model=BehaviorSpecResult)
def get_latest_behavior_result(session_id: UUID) -> BehaviorSpecResult:
    from ruflex.application.behavior import load_latest_behavior_result
    try:
        return load_latest_behavior_result(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted BehaviorSpec result exists in this project.") from error


@app.get("/api/projects/{session_id}/evidence/behavior-specs", response_model=list[BehaviorSpec])
def list_behavior_specs_route(session_id: UUID) -> list[BehaviorSpec]:
    from ruflex.application.behavior import list_behavior_specs
    try:
        return list_behavior_specs(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/evidence/behavior-specs/results", response_model=list[BehaviorSpecResult])
def list_behavior_results_route(session_id: UUID) -> list[BehaviorSpecResult]:
    from ruflex.application.behavior import list_behavior_results
    try:
        return list_behavior_results(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/evidence/behavior-specs/compare", response_model=BehaviorRevisionComparison, status_code=201)
def compare_behavior_results_route(request: CompareBehaviorResultsRequest) -> BehaviorRevisionComparison:
    from ruflex.application.behavior import BehaviorSpecError, compare_behavior_results
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist BehaviorSpec comparison evidence.")
        return compare_behavior_results(session.project.root, request.baseline_result_id, request.candidate_result_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (BehaviorSpecError, ValueError, OSError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/evidence/behavior-specs/comparisons", response_model=list[BehaviorRevisionComparison])
def list_behavior_revision_comparisons_route(session_id: UUID) -> list[BehaviorRevisionComparison]:
    from ruflex.application.behavior import list_behavior_revision_comparisons
    try:
        return list_behavior_revision_comparisons(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/training/studies", response_model=TrainingStudy, status_code=201)
def run_multi_seed_training_study(request: MultiSeedStudyRequest) -> TrainingStudy:
    from ruflex.application.training import TrainingError, run_multi_seed_study
    try:
        session = service.get(request.session_id)
        _require_trainable_model(request.model_kind, request.adapter_key)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot start a study.")
        return run_multi_seed_study(
            session.project.root, name=request.name, model_kind=request.model_kind, seeds=request.seeds, randomness_protocol=request.randomness_protocol, split_seed=request.split_seed, training_seed=request.training_seed, adapter_key=request.adapter_key,
            normalization=request.normalization,
            selection_metric=request.selection_metric, max_epochs=request.max_epochs,
            learning_rate=request.learning_rate, batch_size=request.batch_size,
            patience=request.patience, validation_fraction=request.validation_fraction,
            test_fraction=request.test_fraction, max_rules=request.max_rules,
            **({"membership_kind": request.membership_kind} if request.model_kind == "flat_neuro_fuzzy" else {}),
            split_contract_id=(None if request.split_contract_id is None else str(request.split_contract_id)),
            n_estimators=request.n_estimators, max_depth=request.max_depth,
            hidden_units=request.hidden_units,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/training/study-jobs", response_model=StudyJob, status_code=202)
def start_multi_seed_study_job(request: MultiSeedStudyRequest) -> StudyJob:
    from ruflex.application.training import TrainingError, start_study_job
    try:
        session = service.get(request.session_id)
        _require_trainable_model(request.model_kind, request.adapter_key)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot start a study.")
        return start_study_job(session.project.root, client_request_id=request.client_request_id, name=request.name, model_kind=request.model_kind, seeds=request.seeds, selection_metric=request.selection_metric, randomness_protocol=request.randomness_protocol, split_seed=request.split_seed, training_seed=request.training_seed, normalization=request.normalization, execution_backend_key=request.execution_backend_key, adapter_key=request.adapter_key, split_contract_id=(None if request.split_contract_id is None else str(request.split_contract_id)), max_epochs=request.max_epochs, learning_rate=request.learning_rate, batch_size=request.batch_size, patience=request.patience, validation_fraction=request.validation_fraction, test_fraction=request.test_fraction, max_rules=request.max_rules, **({"membership_kind": request.membership_kind} if request.model_kind == "flat_neuro_fuzzy" else {}), n_estimators=request.n_estimators, max_depth=request.max_depth, hidden_units=request.hidden_units)
    except ProjectError as error:
        raise _project_error(error) from error
    except RuntimeErrorBase as error:
        raise _runtime_error(error) from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="StudyJob persistence failed; look up the request ID before retrying.") from error


@app.get("/api/projects/{session_id}/training/study-jobs/{job_id}", response_model=StudyJob)
def get_study_job(session_id: UUID, job_id: UUID) -> StudyJob:
    from ruflex.application.training import load_study_job
    try:
        return load_study_job(service.get(session_id).project.root, job_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No Study job exists with this id.") from error


@app.get("/api/projects/{session_id}/training/study-jobs", response_model=list[StudyJob])
def list_persisted_study_jobs(session_id: UUID) -> list[StudyJob]:
    from ruflex.application.training import list_study_jobs
    try:
        return list_study_jobs(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.post("/api/projects/{session_id}/training/study-jobs/{job_id}/cancel", response_model=StudyJob)
def cancel_running_study_job(session_id: UUID, job_id: UUID) -> StudyJob:
    from ruflex.application.training import cancel_study_job
    try:
        session = service.get(session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot cancel a study.")
        return cancel_study_job(session.project.root, job_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No Study job exists with this id.") from error


@app.post("/api/projects/{session_id}/training/study-jobs/{job_id}/resume", response_model=StudyJob)
def resume_persisted_study_job(session_id: UUID, job_id: UUID) -> StudyJob:
    from ruflex.application.training import TrainingError, resume_study_job
    try:
        session = service.get(session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot resume a study.")
        return resume_study_job(session.project.root, job_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/training/studies/latest", response_model=TrainingStudy)
def get_latest_training_study(session_id: UUID) -> TrainingStudy:
    from ruflex.application.training import load_latest_training_study
    try:
        return load_latest_training_study(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No training study exists in this project.") from error


@app.get("/api/projects/{session_id}/training/studies/{study_id}", response_model=TrainingStudy)
def get_training_study(session_id: UUID, study_id: UUID) -> TrainingStudy:
    from ruflex.application.training import load_training_study
    try:
        return load_training_study(service.get(session_id).project.root, study_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Training study not found: {study_id}") from error


@app.post("/api/projects/analyses/stability", response_model=StudyStabilityAnalysis, status_code=201)
def create_study_stability_analysis_route(request: CreateStudyStabilityAnalysisRequest) -> StudyStabilityAnalysis:
    from ruflex.application.stability import create_study_stability_analysis
    from ruflex.application.training import TrainingError
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot create stability evidence.")
        return create_study_stability_analysis(session.project.root, request.study_id, evaluation_id=request.evaluation_id, threshold_id=request.threshold_id, high_confidence_threshold=request.high_confidence_threshold, unstable_agreement_threshold=request.unstable_agreement_threshold)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/stability", response_model=list[StudyStabilityAnalysis])
def list_study_stability_analyses_route(session_id: UUID) -> list[StudyStabilityAnalysis]:
    from ruflex.application.stability import list_study_stability_analyses
    try:
        return list_study_stability_analyses(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/analyses/stability/{analysis_id}", response_model=StudyStabilityAnalysis)
def get_study_stability_analysis_route(session_id: UUID, analysis_id: UUID) -> StudyStabilityAnalysis:
    from ruflex.application.stability import load_study_stability_analysis
    from ruflex.application.training import TrainingError
    try:
        return load_study_stability_analysis(service.get(session_id).project.root, analysis_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Study Stability Analysis not found.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/stability-policies", response_model=StabilityGatePolicy, status_code=201)
def create_stability_gate_policy_route(request: CreateStabilityGatePolicyRequest) -> StabilityGatePolicy:
    from ruflex.application.stability import create_stability_gate_policy
    from ruflex.application.training import TrainingError
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot create a Stability Gate policy.")
        return create_stability_gate_policy(session.project.root, request.analysis_id, request.evaluation_id, min_confidence=request.min_confidence, min_class_agreement=request.min_class_agreement, max_probability_std=request.max_probability_std, calibration_id=request.calibration_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/stability-policies", response_model=list[StabilityGatePolicy])
def list_stability_gate_policies_route(session_id: UUID) -> list[StabilityGatePolicy]:
    from ruflex.application.stability import list_stability_gate_policies
    try:
        return list_stability_gate_policies(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error


@app.get("/api/projects/{session_id}/analyses/stability-policies/{policy_id}", response_model=StabilityGatePolicy)
def get_stability_gate_policy_route(session_id: UUID, policy_id: UUID) -> StabilityGatePolicy:
    from ruflex.application.stability import load_stability_gate_policy
    from ruflex.application.training import TrainingError
    try:
        return load_stability_gate_policy(service.get(session_id).project.root, policy_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Stability Gate policy not found: {policy_id}") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/stability-policies/apply", response_model=StabilityGateApplication)
def apply_stability_gate_policy_route(request: ApplyStabilityGatePolicyRequest) -> StabilityGateApplication:
    from ruflex.application.stability import apply_stability_gate_policy
    from ruflex.application.training import TrainingError
    try:
        return apply_stability_gate_policy(service.get(request.session_id).project.root, request.policy_id, request.sample, metadata=request.metadata, generalization_contract_id=request.generalization_contract_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/evaluations", response_model=AnalysisEvaluation, status_code=201)
def create_analysis_evaluation(request: CreateAnalysisEvaluationRequest) -> AnalysisEvaluation:
    from ruflex.application.training import TrainingError, create_validation_evaluation
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an analysis evaluation.")
        return create_validation_evaluation(session.project.root, request.run_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="The selected training run does not exist in this project.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Validation Evaluation persistence failed; look up the selected run before retrying.") from error


@app.get("/api/projects/{session_id}/analyses/evaluations/latest", response_model=AnalysisEvaluation)
def get_latest_analysis_evaluation(session_id: UUID) -> AnalysisEvaluation:
    from ruflex.application.training import TrainingError, load_latest_validation_evaluation
    try:
        return load_latest_validation_evaluation(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted analysis evaluation exists in this project.") from error


@app.get("/api/projects/{session_id}/analyses/evaluations/by-run/{run_id}/latest", response_model=AnalysisEvaluation)
def get_latest_analysis_evaluation_for_run(session_id: UUID, run_id: UUID) -> AnalysisEvaluation:
    from ruflex.application.training import TrainingError, load_latest_validation_evaluation_for_run
    try:
        return load_latest_validation_evaluation_for_run(service.get(session_id).project.root, run_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted validation Evaluation exists for this TrainingRun.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Persisted validation Evaluation lookup failed.") from error


@app.get("/api/projects/{session_id}/analyses/evaluations/{evaluation_id}", response_model=AnalysisEvaluation)
def get_analysis_evaluation(session_id: UUID, evaluation_id: UUID) -> AnalysisEvaluation:
    from ruflex.application.training import TrainingError, load_validation_evaluation
    try:
        return load_validation_evaluation(service.get(session_id).project.root, evaluation_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Evaluation not found: {evaluation_id}") from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/calibrations", response_model=CalibrationTransform, status_code=201)
def fit_analysis_calibration(request: FitAnalysisCalibrationRequest) -> CalibrationTransform:
    from ruflex.application.training import TrainingError, fit_validation_calibration
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot fit a calibration transform.")
        return fit_validation_calibration(session.project.root, request.evaluation_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="The selected validation evaluation does not exist in this project.") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Calibration persistence failed; look up the exact Evaluation before retrying.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/calibrations/latest", response_model=CalibrationTransform)
def get_latest_analysis_calibration(session_id: UUID) -> CalibrationTransform:
    from ruflex.application.training import TrainingError, load_latest_validation_calibration
    try:
        return load_latest_validation_calibration(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted calibration transform exists in this project.") from error


@app.get("/api/projects/{session_id}/analyses/calibrations/by-evaluation/{evaluation_id}/latest", response_model=CalibrationTransform)
def get_latest_analysis_calibration_for_evaluation(session_id: UUID, evaluation_id: UUID) -> CalibrationTransform:
    from ruflex.application.training import TrainingError, load_latest_validation_calibration_for_evaluation
    try:
        return load_latest_validation_calibration_for_evaluation(service.get(session_id).project.root, evaluation_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted calibration exists for this exact Evaluation.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Persisted calibration lookup failed.") from error


@app.get("/api/projects/{session_id}/analyses/calibrations/{calibration_id}", response_model=CalibrationTransform)
def get_analysis_calibration(session_id: UUID, calibration_id: UUID) -> CalibrationTransform:
    from ruflex.application.training import TrainingError, load_validation_calibration
    try:
        return load_validation_calibration(service.get(session_id).project.root, calibration_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Calibration not found: {calibration_id}") from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/thresholds", response_model=DecisionThresholdPolicy, status_code=201)
def select_analysis_threshold(request: SelectAnalysisThresholdRequest) -> DecisionThresholdPolicy:
    from ruflex.application.training import TrainingError, select_validation_threshold
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot select a decision threshold.")
        return select_validation_threshold(
            session.project.root,
            request.evaluation_id,
            calibration_id=request.calibration_id,
            objective=request.objective,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="The selected validation evidence or calibration object does not exist.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Decision-threshold persistence failed; look up the exact Evaluation before retrying.") from error


@app.get("/api/projects/{session_id}/analyses/thresholds/latest", response_model=DecisionThresholdPolicy)
def get_latest_analysis_threshold(session_id: UUID) -> DecisionThresholdPolicy:
    from ruflex.application.training import TrainingError, load_latest_decision_threshold
    try:
        return load_latest_decision_threshold(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted decision-threshold policy exists in this project.") from error


@app.get("/api/projects/{session_id}/analyses/thresholds/by-evaluation/{evaluation_id}/latest", response_model=DecisionThresholdPolicy)
def get_latest_analysis_threshold_for_evaluation(
    session_id: UUID,
    evaluation_id: UUID,
    calibration_source: Literal["raw", "calibrated"],
    calibration_id: UUID | None = None,
) -> DecisionThresholdPolicy:
    from ruflex.application.training import TrainingError, load_latest_validation_threshold_for_evaluation
    if (calibration_source == "raw" and calibration_id is not None) or (calibration_source == "calibrated" and calibration_id is None):
        raise HTTPException(status_code=422, detail="Threshold recovery requires an exact raw or calibrated source binding.")
    try:
        return load_latest_validation_threshold_for_evaluation(
            service.get(session_id).project.root,
            evaluation_id,
            calibration_id,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted threshold exists for this exact Evaluation and calibration.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Persisted threshold lookup failed.") from error


@app.get("/api/projects/{session_id}/analyses/thresholds/{threshold_id}", response_model=DecisionThresholdPolicy)
def get_analysis_threshold(session_id: UUID, threshold_id: UUID) -> DecisionThresholdPolicy:
    from ruflex.application.training import TrainingError, load_decision_threshold
    try:
        return load_decision_threshold(service.get(session_id).project.root, threshold_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Threshold not found: {threshold_id}") from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/selective-policies", response_model=SelectivePredictionPolicy, status_code=201)
def create_selective_policy_route(request: CreateSelectivePolicyRequest) -> SelectivePredictionPolicy:
    from ruflex.application.selective import create_selective_policy
    from ruflex.application.training import TrainingError
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot select a review policy.")
        return create_selective_policy(session.project.root, request.evaluation_id, request.confidence_cutoff, request.calibration_id, request.threshold_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="The selected validation evidence or bound policy object does not exist.") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Selective-policy persistence failed; look up the exact request binding before retrying.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/selective-policies/latest", response_model=SelectivePredictionPolicy)
def get_latest_selective_policy(session_id: UUID) -> SelectivePredictionPolicy:
    from ruflex.application.selective import load_latest_selective_policy
    from ruflex.application.training import TrainingError
    try:
        return load_latest_selective_policy(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted selective-review policy exists in this project.") from error


@app.get("/api/projects/{session_id}/analyses/selective-policies/by-binding/latest", response_model=SelectivePredictionPolicy)
def get_latest_selective_policy_for_binding(
    session_id: UUID,
    evaluation_id: UUID,
    confidence_cutoff: float,
    threshold_id: UUID,
    calibration_id: UUID | None = None,
) -> SelectivePredictionPolicy:
    from ruflex.application.selective import load_latest_selective_policy_for_binding
    from ruflex.application.training import TrainingError
    try:
        return load_latest_selective_policy_for_binding(
            service.get(session_id).project.root,
            evaluation_id,
            confidence_cutoff,
            calibration_id,
            threshold_id,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted selective policy exists for this exact request binding.") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Persisted selective-policy lookup failed.") from error


@app.get("/api/projects/{session_id}/analyses/selective-policies/{policy_id}", response_model=SelectivePredictionPolicy)
def get_selective_policy_route(session_id: UUID, policy_id: UUID) -> SelectivePredictionPolicy:
    from ruflex.application.selective import load_selective_policy
    from ruflex.application.training import TrainingError
    try:
        return load_selective_policy(service.get(session_id).project.root, policy_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Selective-review policy not found: {policy_id}") from error
    except TrainingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/analyses/selective-policies/apply", response_model=SelectiveDecision)
def apply_selective_policy_route(request: ApplySelectivePolicyRequest) -> SelectiveDecision:
    from ruflex.application.selective import apply_selective_policy
    from ruflex.application.training import TrainingError
    try:
        session = service.get(request.session_id)
        return apply_selective_policy(session.project.root, request.policy_id, request.sample, metadata=request.metadata, generalization_contract_id=request.generalization_contract_id)
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

@app.post("/api/projects/evidence/condition-monitoring-demo", response_model=ConditionMonitoringDemo, status_code=201)
def run_condition_monitoring_demo_route(request: RunConditionMonitoringDemoRequest) -> ConditionMonitoringDemo:
    from ruflex.application.demo import run_condition_monitoring_demo
    try:
        session = service.get(request.session_id)
        if session.project.read_only: raise ProjectReadOnlyError("Project was opened read-only and cannot persist a condition-monitoring demo.")
        return run_condition_monitoring_demo(session.project.root, request.telemetry, policy_id=request.policy_id, metadata=request.metadata, generalization_contract_id=request.generalization_contract_id)
    except ProjectError as error: raise _project_error(error) from error
    except (FileNotFoundError, ValueError, OSError) as error: raise HTTPException(status_code=422, detail=str(error)) from error

@app.get("/api/projects/{session_id}/evidence/condition-monitoring-demo/latest", response_model=ConditionMonitoringDemo)
def get_latest_condition_monitoring_demo(session_id: UUID) -> ConditionMonitoringDemo:
    from ruflex.application.demo import load_latest_condition_monitoring_demo
    try: return load_latest_condition_monitoring_demo(service.get(session_id).project.root)
    except ProjectError as error: raise _project_error(error) from error
    except FileNotFoundError as error: raise HTTPException(status_code=404, detail="No persisted condition-monitoring demonstration exists.") from error


@app.post("/api/projects/analyses/final-test", response_model=FinalTestEvaluation, status_code=201)
def evaluate_analysis_final_test(request: EvaluateFinalTestRequest) -> FinalTestEvaluation:
    from ruflex.application.training import TrainingError, evaluate_final_test
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot evaluate the final-test split.")
        return evaluate_final_test(
            session.project.root,
            request.evaluation_id,
            calibration_id=request.calibration_id,
            threshold_id=request.threshold_id,
            selective_policy_id=request.selective_policy_id,
            stability_gate_policy_id=request.stability_gate_policy_id,
        )
    except (TrainingError, ProjectError) as error:
        raise _project_error(error) from error
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=404, detail="The selected validation/policy object does not exist in this project.") from error


@app.get("/api/projects/{session_id}/analyses/final-test/latest", response_model=FinalTestEvaluation)
def get_latest_analysis_final_test(session_id: UUID) -> FinalTestEvaluation:
    from ruflex.application.training import TrainingError, load_latest_final_test_evaluation
    try:
        return load_latest_final_test_evaluation(service.get(session_id).project.root)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No final-test evaluation exists in this project.") from error
    except (TrainingError, ValueError) as error:
        if str(error).startswith("USED_PARTIAL:"):
            raise HTTPException(status_code=409, detail={"code": "TEST_ALREADY_OPENED", "message": "USED_PARTIAL: доступ к тесту уже зарегистрирован, завершённый результат не подтверждён. Повторный запуск и подбор запрещены."}) from error
        raise HTTPException(status_code=422, detail="Persisted final-test evidence is malformed or has mismatched identity.") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Could not read the persisted final-test pointer or evidence.") from error


@app.get("/api/projects/{session_id}/analyses/final-test/{final_test_id}", response_model=FinalTestEvaluation)
def get_analysis_final_test(session_id: UUID, final_test_id: UUID) -> FinalTestEvaluation:
    from ruflex.application.training import TrainingError, load_final_test_evaluation
    try:
        return load_final_test_evaluation(service.get(session_id).project.root, final_test_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Final-test evaluation not found: {final_test_id}") from error
    except (TrainingError, ValueError) as error:
        raise HTTPException(status_code=422, detail="Persisted final-test evidence is malformed or has mismatched identity.") from error


@app.post("/api/projects/analyses/comparisons", response_model=AnalysisComparison, status_code=201)
def create_analysis_comparison(request: CreateAnalysisComparisonRequest) -> AnalysisComparison:
    from ruflex.application.training import TrainingError, create_validation_comparison
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist an analysis comparison.")
        return create_validation_comparison(
            session.project.root,
            request.run_ids,
            include_active_fis=request.include_active_fis,
            expected_fis_id=request.expected_fis_id,
            expected_fis_semantic_hash=request.expected_fis_semantic_hash,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except (TrainingError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/comparisons/latest", response_model=AnalysisComparison)
def get_latest_analysis_comparison(session_id: UUID) -> AnalysisComparison:
    from ruflex.application.training import load_latest_validation_comparison
    try:
        return load_latest_validation_comparison(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted analysis comparison exists in this project.") from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/comparisons/{comparison_id}", response_model=AnalysisComparison)
def get_analysis_comparison(session_id: UUID, comparison_id: UUID) -> AnalysisComparison:
    from ruflex.application.training import load_validation_comparison
    try:
        return load_validation_comparison(service.get(session_id).project.root, comparison_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Comparison not found: {comparison_id}") from error


@app.post("/api/projects/analyses/slices", response_model=SliceAnalysis, status_code=201)
def create_validation_slice_analysis(request: CreateSliceAnalysisRequest) -> SliceAnalysis:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot persist a Slice Analysis.")
        return create_slice_analysis(
            session.project.root,
            evaluation_id=request.evaluation_id,
            definitions=request.definitions,
            metric=request.metric,
            generalization_contract_id=session.project.manifest.active_generalization_contract_id,
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="The selected Evaluation or dataset evidence does not exist.") from error
    except (GeneralizationContractError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/slices/latest", response_model=SliceAnalysis)
def get_latest_validation_slice_analysis(session_id: UUID) -> SliceAnalysis:
    try:
        return load_latest_slice_analysis(service.get(session_id).project.root)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No persisted Slice Analysis exists in this project.") from error
    except (GeneralizationContractError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/analyses/slices/{analysis_id}", response_model=SliceAnalysis)
def get_slice_analysis(session_id: UUID, analysis_id: UUID) -> SliceAnalysis:
    from ruflex.application.generalization import load_slice_analysis
    try:
        return load_slice_analysis(service.get(session_id).project.root, analysis_id)
    except (ProjectError, FileNotFoundError, ValueError) as error:
        if isinstance(error, ProjectError):
            raise _project_error(error) from error
        raise HTTPException(status_code=404, detail=f"Slice analysis not found: {analysis_id}") from error


@app.post("/api/projects/generalization/contracts", response_model=GeneralizationContractResponse, status_code=201)
def create_contract(request: CreateGeneralizationContractRequest) -> GeneralizationContractResponse:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot receive a generalization contract.")
        dataset = load_dataset_contract(session.project.root)
        contract = create_generalization_contract(dataset, request.model_dump(exclude={"session_id"}))
        persist_generalization_contract(session.project.root, contract)
        session.project.manifest.active_generalization_contract_id = contract.contract_id
        service.save(request.session_id)
        return GeneralizationContractResponse(contract=contract, lint=lint_generalization_contract(contract, dataset), recommendations=recommend_split_families(contract))
    except (ProjectError, GeneralizationContractError, OSError) as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=422, detail="Confirm a DatasetContract before declaring generalization.") from error


@app.get("/api/projects/{session_id}/generalization/contracts/active", response_model=GeneralizationContractResponse)
def get_active_generalization_contract(session_id: UUID) -> GeneralizationContractResponse:
    """Restore the project manifest's active generalization contract.

    The contract is a persistent project object, so reopening a Studio project
    must restore it just like the active dataset/model/analysis objects.  Lint
    and split recommendations are recomputed against the currently persisted
    DatasetContract instead of being copied from transient UI state.
    """
    try:
        session = service.get(session_id)
        contract_id = session.project.manifest.active_generalization_contract_id
        if contract_id is None:
            raise FileNotFoundError("No active generalization contract is recorded in the project manifest.")
        dataset = load_dataset_contract(session.project.root)
        contract = load_generalization_contract(session.project.root, contract_id)
        return GeneralizationContractResponse(
            contract=contract,
            lint=lint_generalization_contract(contract, dataset),
            recommendations=recommend_split_families(contract),
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No active generalization contract exists in this project.") from error
    except (GeneralizationContractError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{session_id}/generalization/contracts/{contract_id}", response_model=GeneralizationContractResponse)
def get_generalization_contract(session_id: UUID, contract_id: UUID) -> GeneralizationContractResponse:
    """Open a specific persisted generalization contract from lineage/history."""
    try:
        session = service.get(session_id)
        dataset = load_dataset_contract(session.project.root)
        contract = load_generalization_contract(session.project.root, contract_id)
        return GeneralizationContractResponse(
            contract=contract,
            lint=lint_generalization_contract(contract, dataset),
            recommendations=recommend_split_families(contract),
        )
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Generalization contract not found: {contract_id}") from error
    except (GeneralizationContractError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post(
    "/api/projects/generalization/contracts/{contract_id}/classify",
    response_model=ScopeClassification,
)
def classify_generalization_sample(
    contract_id: UUID,
    request: ClassifyGeneralizationScopeRequest,
) -> ScopeClassification:
    """Classify one sample against the declared scope without evaluating a model.

    This endpoint is deliberately metadata-only.  It does not infer missing
    metadata, inspect final-test data, or turn an ALLOW result into evidence of
    predictive generalization.
    """
    try:
        session = service.get(request.session_id)
        contract = load_generalization_contract(session.project.root, contract_id)
        return classify_scope(contract, request.sample_metadata)
    except ProjectError as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=f"Generalization contract not found: {contract_id}") from error
    except (GeneralizationContractError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/projects/generalization/contracts/{contract_id}/freeze", response_model=GeneralizationContractResponse)
def freeze_contract(contract_id: UUID, request: SessionRequest) -> GeneralizationContractResponse:
    try:
        session = service.get(request.session_id)
        if session.project.read_only:
            raise ProjectReadOnlyError("Project was opened read-only and cannot freeze a generalization contract.")
        dataset = load_dataset_contract(session.project.root)
        frozen = freeze_generalization_contract(load_generalization_contract(session.project.root, contract_id), dataset)
        persist_generalization_contract(session.project.root, frozen)
        session.project.manifest.active_generalization_contract_id = frozen.contract_id
        service.save(request.session_id)
        return GeneralizationContractResponse(contract=frozen, lint=lint_generalization_contract(frozen, dataset), recommendations=recommend_split_families(frozen))
    except (ProjectError, GeneralizationContractError, OSError) as error:
        raise _project_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Generalization contract was not found.") from error


class SaveResearchRequest(SessionRequest):
    plan: ResearchPlanInput


class ResearchActionRequest(SessionRequest):
    experiment_id: UUID


class ResearchFinalTestRequest(ResearchActionRequest):
    confirmed: bool = False


class ResearchInspectionRequest(ResearchActionRequest):
    cell: str
    source_row: int = Field(ge=0)


class ResearchExplanationRequest(ResearchInspectionRequest):
    method: Literal["occlusion", "shap", "tree_shap", "integrated_gradients", "gradient_shap"] = "occlusion"


def _research_root(session_id: UUID, *, write: bool = False):
    session = service.get(session_id)
    if write and session.project.read_only:
        raise ProjectReadOnlyError("Project was opened read-only.")
    return session.project.root


def _research_call(session_id, operation, *, write=False):
    from ruflex.application.training import TrainingError
    from ruflex.application.evidence import EvidenceError
    from ruflex.application.artifacts import ArtifactIntegrityError
    try:
        return operation(_research_root(session_id, write=write))
    except ProjectError as error:
        raise _project_error(error) from error
    except RuntimeErrorBase as error:
        raise _runtime_error(error) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (ValueError, KeyError, TrainingError, EvidenceError, ArtifactIntegrityError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Research Studio persistence failed: {error}") from error


@app.post("/api/projects/research/plans", response_model=Job, status_code=201)
def save_research_route(request: SaveResearchRequest):
    from ruflex.application.research import save_experiment
    return _research_call(request.session_id, lambda root: save_experiment(root, request.plan), write=True)


@app.get("/api/projects/{session_id}/research/plans", response_model=list[Job])
def list_research_route(session_id: UUID):
    from ruflex.application.research import list_experiments
    return _research_call(session_id, list_experiments)


@app.get("/api/projects/{session_id}/research/plans/{experiment_id}")
def get_research_route(session_id: UUID, experiment_id: UUID):
    from ruflex.application.research import experiment_view
    return _research_call(session_id, lambda root: experiment_view(root, experiment_id))


@app.post("/api/projects/research/start", response_model=Job, status_code=202)
def start_research_route(request: ResearchActionRequest):
    from ruflex.application.research import start_experiment
    return _research_call(request.session_id, lambda root: start_experiment(root, request.experiment_id), write=True)


@app.post("/api/projects/research/final-test", response_model=Job, status_code=202)
def final_research_route(request: ResearchFinalTestRequest):
    from ruflex.application.research import open_final_test
    return _research_call(request.session_id, lambda root: open_final_test(root, request.experiment_id, request.confirmed), write=True)


@app.get("/api/projects/{session_id}/research/plans/{experiment_id}/cells/{cell}")
def research_cell_route(session_id: UUID, experiment_id: UUID, cell: str):
    from ruflex.application.research import cell_detail
    return _research_call(session_id, lambda root: cell_detail(root, experiment_id, cell))


@app.get("/api/projects/{session_id}/training/runs/{run_id}/fnf")
def training_fnf_route(session_id: UUID, run_id: UUID):
    from ruflex.application.research import flat_run_structure
    from ruflex.application.training import load_training_run
    return _research_call(session_id, lambda root: flat_run_structure(root, load_training_run(root, run_id)))


@app.get("/api/projects/{session_id}/research/plans/{experiment_id}/cells/{cell}/fnf")
def research_fnf_route(session_id: UUID, experiment_id: UUID, cell: str):
    from ruflex.application.research import fnf_structure
    return _research_call(session_id, lambda root: fnf_structure(root, experiment_id, cell))


@app.get("/api/projects/{session_id}/research/plans/{experiment_id}/cells/{cell}/deep-inspection")
def research_deep_inspection_route(session_id: UUID, experiment_id: UUID, cell: str, source_row: int):
    from ruflex.application.research import deep_inspection
    return _research_call(session_id, lambda root: deep_inspection(root, experiment_id, cell, source_row))


@app.post("/api/projects/research/deep-inspection")
def save_research_deep_inspection_route(request: ResearchInspectionRequest):
    from ruflex.application.research import deep_inspection
    return _research_call(request.session_id, lambda root: deep_inspection(root, request.experiment_id, request.cell, request.source_row, save=True), write=True)


@app.get("/api/projects/{session_id}/research/plans/{experiment_id}/cells/{cell}/explanations")
def research_saved_explanations_route(session_id: UUID, experiment_id: UUID, cell: str):
    from ruflex.application.research import saved_explanations
    return _research_call(session_id, lambda root: saved_explanations(root, experiment_id, cell))


@app.post("/api/projects/research/explain")
def research_explanation_route(request: ResearchExplanationRequest):
    from ruflex.application.research import explain_cell
    return _research_call(request.session_id, lambda root: explain_cell(root, request.experiment_id, request.cell, request.source_row, request.method), write=True)


@app.post("/api/projects/research/export")
def research_export_route(request: ResearchActionRequest):
    from ruflex.application.research import export_experiment
    payload, sha = _research_call(request.session_id, lambda root: export_experiment(root, request.experiment_id), write=True)
    return Response(content=payload, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="research-{request.experiment_id}.zip"', "X-Artifact-SHA256": sha})
