export type ProjectSummary = {
  session_id: string;
  project_id: string;
  name: string;
  description: string | null;
  root: string;
  schema_version: number;
  read_only: boolean;
  modified_at: string;
};
export type ModelCatalogEntry = { key: string; label: string; family: string; available: boolean; capabilities: Record<string, boolean>; limitation: string | null; runtime?: { adapter_key: string; adapter_version: string } };
export type ModelCapabilityContract = {
  key: string; display_name: string; version: string; provider: string; family: string;
  adapter_key?: string; adapter_version?: string;
  supported_tasks: string[]; training_model_kinds: string[]; model_kind_tasks?: Record<string, string[]>; input_modalities: string[]; available: boolean;
  unavailability_reason: string | null; capabilities: Record<string, boolean>;
  supported_explainers: string[]; export_formats: string[]; config_schema: Record<string, unknown>;
  defaults: Record<string, unknown>; parameter_constraints: Record<string, unknown>;
  optional_dependencies: string[]; evidence_objects_produced: string[]; limitations: string[];
};
export type PluginDescriptor = { key: string; version: string; kind: "model_adapter" | "explainer" | "explanation_validator" | "metric" | "exporter" | "execution_backend"; capabilities: Record<string, boolean>; config_schema: Record<string, unknown>; input_schema: Record<string, unknown>; output_schema: Record<string, unknown>; trusted: boolean; scientific_note: string };
export type ExecutionBackendDescriptor = { identity: { key: string; version: string; provider: string; kind: "execution_backend" }; supports_cancel: boolean; supports_resume: boolean };
export type RuntimeExplainerDescriptor = { identity: { key: string; version: string; provider: string; kind: "explainer" }; supported_tasks: string[] };
export type RuntimeValidatorDescriptor = { identity: { key: string; version: string; provider: string; kind: "explanation_validator" } };
export type RunCapabilityNegotiation = {
  schema_version: number;
  run_id: string;
  model_kind: string;
  model_artifact_sha256: string;
  decisions: Array<{
    capability: "occlusion" | "shap" | "tree_shap" | "integrated_gradients" | "gradient_shap" | "exact_tree_path";
    status: "AVAILABLE" | "NOT_APPLICABLE" | "UNAVAILABLE_RUNTIME" | "INCOMPATIBLE_VERSION" | "BROKEN_ARTIFACT";
    reason_code: "AVAILABLE" | "CAPABILITY_UNAVAILABLE";
    detail: string;
  }>;
  scientific_note: string;
};

export type LineageNode = {
  id: string;
  kind: string;
  label: string;
  detail: string | null;
  target: "PROJECT" | "DATA" | "MODELS" | "STUDIES" | "ANALYSES" | "EVIDENCE";
  object_id: string | null;
  status: string | null;
  bindings?: Record<string, string>;
};
export type LineageEdge = { source: string; target: string; relation: string };
export type LineageGraph = { schema_version: number; nodes: LineageNode[]; edges: LineageEdge[]; scientific_note: string };

export type ArtifactRecord = {
  sha256: string;
  size_bytes: number;
  media_type: string;
  source_kind: string;
  original_name: string | null;
  parent_artifacts: string[];
  relative_blob_path: string;
  created_at: string;
};
export type DatasetProfile = {
  row_count: number;
  id_candidates: string[];
  columns: Array<{
    name: string;
    semantic_type: string;
    dtype: string;
    nullable: boolean;
    proposed_role: "feature" | "id_candidate";
    role_confidence: number;
    role_reason: string;
  }>;
};
export type DatasetConfirmation = {
  contract: {
    dataset_fingerprint: string;
    source_artifact_sha256: string;
    target: string;
    task: string;
    feature_columns: string[];
    id_columns: string[];
    excluded_columns: string[];
    source_format: "csv" | "xlsx";
    row_identity_scheme: string;
    role_decisions: Record<string, "target" | "feature" | "id" | "excluded">;
  };
  audit: {
    findings: Array<{
      code: string;
      severity: string;
      evidence: Record<string, unknown>;
      remediation: string;
    }>;
  };
};
export type ScopeRule = {
  field: string;
  operator: "in" | "not_in" | "between" | "present" | "custom";
  value: unknown;
  rationale: string;
};

export type ScopeClassification = {
  disposition: "ALLOW" | "BLOCK" | "REVIEW";
  reasons: string[];
};

export type GeneralizationContract = {
  contract_id: string;
  intended_use: string;
  frozen_at: string | null;
  unsupported_action: "BLOCK" | "REVIEW";
  supported_scope: ScopeRule[];
  forbidden_scope: ScopeRule[];
  required_subgroups: ScopeRule[];
  novelty_axes: Array<{
    axis: string;
    expected_future_relation: string;
    evaluation_requirement: string;
  }>;
};
export type GeneralizationResponse = {
  contract: GeneralizationContract;
  lint: {
    can_freeze: boolean;
    findings: Array<{ code: string; message: string }>;
  };
  recommendations: Array<{ family: string; rationale: string }>;
};
export type BehaviorSpec = {
  spec_id: string; created_at?: string; run_id: string | null; model_artifact_sha256: string | null; fis_id: string | null; fis_semantic_hash: string | null; name: string;
  kind: "output_range" | "monotonic_pair" | "invariance_pair" | "symmetry_pair" | "bounded_perturbation" | "categorical_invariance" | "forbidden_region" | "required_order" | "domain_constraint" | "regression_case" | "batch_regression_suite";
  sample: Record<string, number>; comparison_sample: Record<string, number> | null;
  minimum: number | null; maximum: number | null;
  expected_direction: "nondecreasing" | "nonincreasing" | null; maximum_delta?: number | null; cases?: Array<{ name: string; sample: Record<string, number>; minimum?: number | null; maximum?: number | null }>; tolerance: number; rationale: string;
};
export type BehaviorSpecResult = {
  schema_version?: 1 | 2; result_id: string; created_at?: string; spec_id: string; run_id: string | null; model_artifact_sha256: string | null; fis_id: string | null; fis_semantic_hash: string | null;
  status: "PASS" | "FAIL"; observed_output: number; comparison_output: number | null; detail: string; observations?: Array<{ name: string; output: number; status: "PASS" | "FAIL"; detail: string }>;
  exact_fis_traces?: Record<string, FISTrace>;
};
export type BehaviorRevisionComparison = {
  comparison_id: string; requirement_identity: string; baseline_result_id: string; candidate_result_id: string;
  baseline_status: "PASS" | "FAIL"; candidate_status: "PASS" | "FAIL";
  transition: "PASS_TO_PASS" | "PASS_TO_FAIL" | "FAIL_TO_PASS" | "FAIL_TO_FAIL";
  regression_detected: boolean; baseline_binding: string; candidate_binding: string; scientific_note: string;
};
export type SelectivePredictionPolicy = {
  policy_id: string; evaluation_id: string; run_id: string; calibration_id: string | null;
  class_threshold_id: string; class_threshold: number; fit_sample_identity: string;
  confidence_cutoff: number; probability_source: "raw" | "calibrated"; risk_coverage: Array<{ confidence_cutoff: number; coverage: number; accepted_risk: number | null; accepted_count: number }>;
  scientific_note: string;
};
export type ExplanationReproducibilityAnalysis = {
  analysis_id: string; run_ids: string[]; explanation_ids: string[]; validation_case_identities: string[];
  explanation_method: string; reference_protocol: string; prediction_agreement: Record<string, number>;
  explanation_agreement: Record<string, number>; pairwise: Array<{ left_run_id: string; right_run_id: string; prediction_mean_absolute_difference: number; prediction_class_agreement: number | null; explanation_spearman: number | null; explanation_sign_agreement: number; top_k_overlap: number; case_count: number }>;
  per_feature_variability: Array<{ feature: string; mean_attribution: number; standard_deviation: number; sign_agreement: number }>; warnings: string[]; scientific_note: string;
};
export type StudyStabilityAnalysis = {
  schema_version: number; analysis_id: string; study_id: string; dataset_fingerprint: string | null; dataset_artifact_sha256: string | null; mode: "TRAINING_VARIABILITY" | "SPLIT_VARIABILITY" | "COMBINED_VARIABILITY" | "LEGACY_COMBINED"; split_identity: string | null; split_seeds: number[]; model_kind: string;
  task: "binary_classification"; run_ids: string[]; training_seeds: number[]; split_seed: number | null; evaluation_case_identity: string | null; evaluation_id: string | null; class_threshold_id: string | null; decision_threshold: number | null; validation_alignment_status: "EXACT_MATCH" | "MIXED_CASE_IDENTITIES" | "NOT_APPLICABLE"; applicability: "APPLICABLE" | "NOT_APPLICABLE"; applicability_reason: string | null;
  selected_run_id: string; case_count: number; case_support_requirement: number; probability_source: "raw"; metric_distributions: Record<string, { mean: number; std: number; minimum: number; maximum: number; median: number; iqr: number }>;
  cases: Array<{ case_id: string; source_row: number | null; row_identity: string | null; run_support_count: number; run_support_fraction: number; target: number; selected_run_probability: number; selected_run_class: number | null; mean_probability: number; std_probability: number; min_probability: number; max_probability: number; probability_range: number; majority_class: number | null; majority_class_agreement: number | null; selected_run_agreement: number | null; positive_vote_fraction: number | null; vote_entropy: number | null; run_probabilities: Record<string, number>; run_labels: Record<string, number> }>;
  high_confidence_threshold: number; unstable_agreement_threshold: number; high_confidence_instability_rate: number | null; high_confidence_case_count: number; high_confidence_unstable_case_count: number; warnings: string[]; scientific_note: string;
};
export type StabilityGatePolicy = {
  policy_id: string; study_id: string; stability_analysis_id: string; selected_run_id: string; evaluation_id: string; class_threshold_id: string | null; decision_threshold: number | null; calibration_id: string | null; dataset_fingerprint: string | null; dataset_artifact_sha256: string | null; model_kind: string; source_split: "validation"; fit_sample_identity: string; run_ids: string[]; required_run_support: number; probability_source: "raw"; analysis_schema_version: number;
  min_confidence: number; min_class_agreement: number; max_probability_std: number; test_status: "LOCKED_NOT_EVALUATED";
  decisions: Array<{ case_id: string; disposition: "ACCEPT" | "REVIEW" | "BLOCK"; reasons: Array<"LOW_CONFIDENCE" | "RUN_DISAGREEMENT" | "HIGH_DISPERSION" | "OUT_OF_SCOPE" | "INSUFFICIENT_RUN_SUPPORT">; selected_run_probability: number; confidence: number; majority_class_agreement: number; selected_run_agreement: number; probability_std: number; run_support_count: number }>;
  risk_coverage: Array<{ policy: "NO_REVIEW" | "RANDOM_REVIEW" | "CONFIDENCE_ONLY" | "STABILITY_AWARE"; coverage: number; accepted_count: number; accepted_risk: number | null }>;
  scientific_note: string;
};
export type StabilityGateApplication = { policy_id: string; selected_run_id: string; disposition: "ACCEPT" | "REVIEW" | "BLOCK"; reasons: Array<"LOW_CONFIDENCE" | "RUN_DISAGREEMENT" | "HIGH_DISPERSION" | "OUT_OF_SCOPE" | "INSUFFICIENT_RUN_SUPPORT">; selected_run_probability: number; predicted_label: number; confidence: number; majority_class_agreement: number; selected_run_agreement: number; probability_std: number; run_support_count: number; run_probabilities: Record<string, number> };
export type ExhaustiveLabResult = { result_id: string; kind: "decision_tree_structure" | "fis_discrete_grid"; exactness_label: "EXACT_FINITE_STRUCTURE" | "EXACT_ON_DECLARED_DISCRETE_GRID"; run_id: string | null; fis_semantic_hash: string | null; requested_grid_points?: number | null; declared_grid: Record<string, number[]>; state_count: number; state_estimate: number; max_states: number; paths: Array<Record<string, unknown>>; uncovered_states: Array<Record<string, unknown>>; dead_rules: string[]; conflict_states: Array<Record<string, unknown>>; scientific_note: string };
export type AssuranceCase = { assurance_id: string; gates: Array<{ key: string; status: "PASS" | "WARN" | "FAIL" | "NOT_AVAILABLE"; evidence: string[]; risk: string | null }>; claims: Array<{ claim_id: string; statement: string; status: "SUPPORTED" | "QUALIFIED" | "UNSUPPORTED"; evidence_ids: string[]; assumptions: string[]; limitations: string[] }>; unresolved_risks: string[]; scientific_note: string };
export type VerificationBundle = { bundle_id: string; created_at: string; assurance_id: string; sha256: string; entry_count: number; manifest_sha256: string; inspection_first: boolean; excluded: string[] };
export type VerificationBundleValidation = { bundle_path: string; status: "PASS" | "FAIL"; bundle_sha256: string | null; manifest_sha256: string | null; checked_entries: number; errors: string[]; warnings: string[]; scientific_note: string };
export type ProjectIntegrityReport = { project_id: string; status: "PASS" | "WARN" | "FAIL"; checked_objects: number; issues: Array<{ code: string; status: "WARN" | "FAIL"; path: string; detail: string }>; scientific_note: string };
export type ConditionMonitoringDemo = { demo_id: string; policy_id: string; telemetry: Record<string, number>; metadata?: Record<string, unknown>; generalization_contract_id?: string | null; predicted_class: number; probability: number; confidence: number; decision: "ACCEPT" | "REVIEW" | "OUT_OF_SCOPE"; scope_disposition: string; explanation_id: string | null; explanation_check_id: string | null; assurance_id: string | null; verification_bundle_sha256: string | null; explanation_note: string; safety_note: string };

const apiBase = import.meta.env.VITE_RUFLEX_API_URL ?? "http://127.0.0.1:8010";

export type ProductErrorCode =
  | "INVALID_STATE"
  | "NOT_APPLICABLE"
  | "BROKEN_PROVENANCE"
  | "ARTIFACT_MISSING"
  | "HASH_MISMATCH"
  | "POLICY_FROZEN"
  | "TEST_ALREADY_OPENED"
  | "CAPABILITY_UNAVAILABLE"
  | "PROJECT_BUSY"
  | "ALPHA_SCOPE"
  | "PROJECT_READ_ONLY"
  | "RESOURCE_NOT_FOUND"
  | "VALIDATION_FAILED"
  | "REQUEST_INVALID"
  | "RUNTIME_NOT_FOUND"
  | "RUNTIME_DUPLICATE"
  | "RUNTIME_UNTRUSTED"
  | "RUNTIME_VERSION_MISMATCH"
  | "RUNTIME_DEPENDENCY_MISSING"
  | "RUNTIME_INCOMPATIBLE"
  | "RUNTIME_EXECUTION_FAILED"
  | "PRODUCT_ERROR";

export class ProductApiError extends Error {
  readonly code: ProductErrorCode;
  readonly status: number;
  readonly detail: unknown;

  constructor({ code, status, detail }: { code: ProductErrorCode; status: number; detail: unknown }) {
    const nestedMessage = detail && typeof detail === "object" && !Array.isArray(detail)
      ? (detail as { message?: unknown }).message
      : null;
    super(typeof detail === "string" ? detail : typeof nestedMessage === "string" ? nestedMessage : code === "REQUEST_INVALID" ? "The request is incomplete or invalid." : `Request failed (${status}).`);
    this.name = "ProductApiError";
    this.code = code;
    this.status = status;
    this.detail = detail;
  }
}

function productApiError(status: number, payload: unknown): ProductApiError {
  const record = payload && typeof payload === "object" ? payload as { code?: unknown; detail?: unknown } : {};
  const code = typeof record.code === "string" ? record.code as ProductErrorCode : "PRODUCT_ERROR";
  return new ProductApiError({ code, status, detail: record.detail ?? `Request failed (${status})` });
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw productApiError(response.status, payload);
  }
  return response.json() as Promise<T>;
}

async function requestText(path: string): Promise<string> {
  const response = await fetch(`${apiBase}${path}`);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw productApiError(response.status, payload);
  }
  return response.text();
}

async function requestBlob(path: string, body?: unknown): Promise<Blob> {
  const response = await fetch(`${apiBase}${path}`, body === undefined ? undefined : {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw productApiError(response.status, payload);
  }
  return response.blob();
}

export type ExpertRule = {
  rule_id?: string;
  feature: string;
  operator: ">" | ">=" | "<" | "<=";
  threshold: number;
  bound: "lower" | "upper";
  value: number;
};

export type ExpertFineTuneConfig = {
  learning_rate: number;
  batch_size: number;
  patience: number | null;
};

export type ExpertRevision = {
  schema_version: 1 | 2 | 3;
  kind?: "native_parameter_edit";
  audit?: {request_id: string; producer: string; binding: NativeBinding; split_identity: string; payload_sha256: string;
    edits: (NativeEdit & {raw_before: string; raw_after: string; after_bits: string})[]};
  source_run_id: string;
  source_model_sha256: string;
  preprocessing_sha256: string;
  split_identity: string;
  revision_id: string;
  parent_revision_id: string | null;
  model_sha256: string;
  rules: ExpertRule[];
  fine_tuning_epochs: number | null;
  fine_tuning_config?: ExpertFineTuneConfig | null;
  fine_tuning_summary?: {epochs_ran: number; best_epoch: number; validation_loss: number;
    learning_rate: number; batch_size: number | null; patience: number | null} | null;
};

export type ExpertForecast = {
  prediction_id: string;
  revision_id: string | null;
  model_sha256: string;
  inputs: Record<string, number>;
  base_prediction: number;
  final_prediction: number;
  matched_rule_ids: string[];
};

export type ExpertInference = Omit<ExpertForecast, "prediction_id"> & {source_run_id: string};

export type ExpertHistory = { revisions: ExpertRevision[]; predictions: ExpertForecast[] };
export type ExpertBatch = {
  batch_id: string; revision_id: string | null; kind: "csv" | "validation";
  inputs: Record<string, number>[]; case_ids: string[];
  base_predictions: number[]; final_predictions: number[]; matched_rule_ids: string[][];
  base_metrics: Record<string, number> | null; final_metrics: Record<string, number> | null;
};
export type InitSettings = {split_contract_id: string; split_seed: number; training_seed: number;
  normalization: "none" | "standard" | "minmax"; max_rules: number};
export type InitCatalog = {binding: string; normalization: string; cells: (NativeEdit & {
  feature: string; term: string; parameter: "center" | "width"; original_units: number | null;
  raw: NativeScalar; effective: NativeScalar;
})[]};
export type InitDraft = {binding: string; edits: NativeEdit[]; settings: InitSettings};
export type InitReceipt = {sha256:string; state_sha256:string; binding:string; identity:Record<string,unknown>};
export type InitFitRequest = InitSettings & {request_id:string; initialization_artifact_sha256:string;
  max_epochs:number; learning_rate:number; batch_size:number; patience:number | null; rigor_profile:string};
const initializationPath = (session: string) => `/api/projects/${session}/training/initializations`;

export type NativeScalar = {decimal: string; bits: string};
export type NativeBinding = {source_run_id: string; revision_id: string | null; parent_model_sha256: string;
  structure_sha256: string; preprocessing_sha256: string; bounds_sha256: string};
export type NativeParameterTensor = {
  key: string; dtype: "torch.float32"; shape: number[]; axes: {kind: string; labels: string[]}[];
  coordinate_space: "model_inputs" | "hidden_concepts" | "decision_inputs"; transform: "identity" | "sigmoid" | "softplus_min_spread";
  values: {index: number[]; raw: NativeScalar; effective: NativeScalar}[];
};
export type NativeParameterSpec = {schema_version: 1; binding: NativeBinding; bounds: ExpertRule[];
  normalization_mode: string; tensors: NativeParameterTensor[]};
export type NativeEdit = {tensor_key: string; index: number[]; expected_before: string; value: string};
export type NativeDraft = {binding: NativeBinding; edits: NativeEdit[]};
export type NativePreview = {preview_only: true; binding: NativeBinding; bounds: ExpertRule[]; changed_count: number;
  changes: (NativeEdit & {raw_before: NativeScalar; raw_after: NativeScalar; effective_before: NativeScalar;
    effective_after: NativeScalar; changed: boolean})[]};
export type NativeRules = {
  schema_version: number; rules_sha256: string; structure_sha256?: string;
  source_run_id: string; revision_id: string | null; model_sha256: string;
  preprocessing_sha256: string; editable: false;
  feature_columns: string[]; scope: string;
  layers: {address: string; kind: string; block_name: string; stage_name: string | null;
    variables: {name: string; terms: string[]; membership_kind: string;
      parameters: Record<string, unknown>; effective_parameters: Record<string, unknown>;
      parameter_metadata: Record<string, {dtype: string; shape: number[]}>}[];
    rules: {rule_id: string; rule_index: number; rule_name: string; antecedent: string;
      consequent: string; gate_probability: number; parameters: Record<string, unknown>;
      parameter_metadata: Record<string, {dtype: string; shape: number[]}>}[];
  }[];
};

export type ComparedExpertRevision = {
  revision_id: string; model_sha256: string; preprocessing_sha256: string;
  rules_sha256: string; structure_sha256: string; mandatory_bounds_sha256: string;
};
export type ExpertRevisionComparison = {
  schema_version: 1; source_run_id: string;
  baseline: ComparedExpertRevision; candidate: ComparedExpertRevision;
  mandatory_bounds: {
    added: (ExpertRule & {rule_id: string})[]; removed: (ExpertRule & {rule_id: string})[];
    modified: {rule_id: string; before: ExpertRule & {rule_id: string}; after: ExpertRule & {rule_id: string}}[];
  };
  native_changes: {address: string; before: unknown; after: unknown;
    metadata: {dtype: string; shape: number[]}}[];
  scope: string;
};

function expertPath(session: string, run: string) {
  return `/api/projects/${session}/training/${run}/expert-rules`;
}

export type ExternalPredictionSummary = { artifact_sha256: string; prediction_id: string; created_at: string; run_id: string; model_kind: string; input_filename: string; row_count: number };
export type ExternalPredictionReceipt = { artifact_sha256: string; result: {
  prediction_id: string; purpose: "EXTERNAL_PREDICTION"; run_id: string; model_kind: string; task: "regression" | "binary_classification";
  adapter_identity: string; model_artifact_sha256: string; preprocessing_artifact_sha256: string;
  input_sha256: string; input_filename: string; row_count: number; has_target: boolean; labelled_count: number;
  metrics: Record<string, number>; missing_feature_counts: Record<string, number>; unknown_category_counts: Record<string, number>;
  rows: Array<{row: number; prediction: number; probability: number | null; truth: number | null}>;
  scientific_note: string;
}};

export const studioApi = {
  commitNativeParameters: (session: string, run: string, draft: NativeDraft, request_id: string) =>
    request<ExpertRevision>(`${expertPath(session, run)}/native-parameters/commit`, {...draft, request_id}),
  nativeParameterSpec: (session: string, run: string, revision_id: string | null) =>
    request<NativeParameterSpec>(`${expertPath(session, run)}/native-parameters/spec`, {revision_id}),
  previewNativeParameters: (session: string, run: string, draft: NativeDraft) =>
    request<NativePreview>(`${expertPath(session, run)}/native-parameters/preview`, draft),
  compareExpertRevisions: (session: string, run: string, baseline: string, candidate: string) =>
    request<ExpertRevisionComparison>(`${expertPath(session, run)}/compare?baseline_id=${encodeURIComponent(baseline)}&candidate_id=${encodeURIComponent(candidate)}`),
  nativeExpertChanges: (session: string, run: string, revision: string) =>
    request<{source_run_id: string; revision_id: string; parent_revision_id: string | null;
      parent_model_sha256: string; model_sha256: string;
      changes: {address: string; before: unknown; after: unknown}[]}>(
        `${expertPath(session, run)}/native-parameter-changes/${encodeURIComponent(revision)}`),
  nativeExpertRules: (session: string, run: string, revision: string | null) =>
    request<NativeRules>(`${expertPath(session, run)}/native-rules${revision ? `?revision_id=${encodeURIComponent(revision)}` : ""}`),
  nativeExpertRulesSnapshot: async (session: string, run: string, revision: string | null) => {
    // Keep the server's JSON, not JSON.stringify of the browser's numeric representation.
    const json = await requestText(`${expertPath(session, run)}/native-rules${revision ? `?revision_id=${encodeURIComponent(revision)}` : ""}`);
    return {rules: JSON.parse(json) as NativeRules, json};
  },
  downloadExpertPackage: (session: string, run: string, revision: string) =>
    requestBlob(`${expertPath(session, run)}/packages/${revision}`),
  verifyExpertPackage: (session: string, zip_base64: string) =>
    request<{valid: boolean; sha256: string; scope: string}>(`/api/projects/${session}/expert-rules/verify-package`, {zip_base64}),
  expertBatches: (session: string, run: string) => request<ExpertBatch[]>(`${expertPath(session, run)}/batches`),
  predictExpertCSV: (session: string, run: string, revision_id: string | null, csv_text: string, request_id: string) =>
    request<ExpertBatch>(`${expertPath(session, run)}/batches`, {revision_id, csv_text, request_id}),
  evaluateExpertValidation: (session: string, run: string, revision_id: string, request_id: string) =>
    request<ExpertBatch>(`${expertPath(session, run)}/validation`, {revision_id, request_id}),
  downloadExpertCSV: (session: string, run: string, batch: string) =>
    requestBlob(`${expertPath(session, run)}/batches/${batch}/csv`),
  startExpertJob: (session: string, run: string, revision_id: string | null, epochs: number, request_id: string, config?: ExpertFineTuneConfig) =>
    request<ProductJob>(`${expertPath(session, run)}/jobs`, {revision_id, epochs, request_id, config}),
  expertJob: (session: string, run: string, job: string) => request<ProductJob>(`${expertPath(session, run)}/jobs/${job}`),
  controlExpertJob: (session: string, run: string, job: string, action: "cancel" | "resume") =>
    request<ProductJob>(`${expertPath(session, run)}/jobs/${job}/${action}`, {}),
  expertHistory: (session: string, run: string) => request<ExpertHistory>(expertPath(session, run)),
  saveExpertRules: (session: string, run: string, rules: ExpertRule[], parent_revision_id: string | null, request_id?: string) =>
    request<ExpertRevision>(expertPath(session, run), { rules, parent_revision_id, request_id }),
  inferExpertModel: (session: string, run: string, inputs: Record<string, number>, revision_id: string | null) =>
    request<ExpertInference>(`${expertPath(session, run)}/inference`, {inputs, revision_id}),
  predictWithExpertRules: (session: string, run: string, inputs: Record<string, number>, revision_id: string | null, request_id?: string) =>
    request<ExpertForecast>(`${expertPath(session, run)}/predict`, { inputs, revision_id, request_id }),
  fineTuneExpertModel: (session: string, run: string, revision_id: string | null, epochs: number, request_id?: string, config?: ExpertFineTuneConfig) =>
    request<ExpertRevision>(`${expertPath(session, run)}/fine-tune`, { revision_id, epochs, request_id, config }),

  runExternalPrediction: (sessionId: string, runId: string, filename: string, contentBase64: string) => request<ExternalPredictionReceipt>("/api/projects/external-predictions", {session_id: sessionId, run_id: runId, filename, content_base64: contentBase64, external_data_confirmed: true}),
  listExternalPredictions: (sessionId: string) => request<ExternalPredictionSummary[]>(`/api/projects/${sessionId}/external-predictions`),
  getExternalPrediction: (sessionId: string, digest: string) => request<ExternalPredictionReceipt>(`/api/projects/${sessionId}/external-predictions/${digest}`),
  downloadExternalPrediction: (sessionId: string, digest: string) => requestBlob(`/api/projects/${sessionId}/external-predictions/${digest}/csv`),
  listResearch: (sessionId: string) => request<ResearchJob[]>(`/api/projects/${sessionId}/research/plans`),
  saveResearch: (sessionId: string, plan: ResearchPlan) => request<ResearchJob>("/api/projects/research/plans", {session_id: sessionId, plan}),
  researchView: (sessionId: string, id: string) => request<ResearchView>(`/api/projects/${sessionId}/research/plans/${id}`),
  startResearch: (sessionId: string, id: string) => request<ResearchJob>("/api/projects/research/start", {session_id: sessionId, experiment_id: id}),
  finalResearch: (sessionId: string, id: string) => request<ResearchJob>("/api/projects/research/final-test", {session_id: sessionId, experiment_id: id, confirmed: true}),
  researchCell: (sessionId: string, id: string, cell: string) => request<ResearchDetail>(`/api/projects/${sessionId}/research/plans/${id}/cells/${encodeURIComponent(cell)}`),
  researchFnf: (sessionId: string, id: string, cell: string) => request<ResearchFNF>(`/api/projects/${sessionId}/research/plans/${id}/cells/${encodeURIComponent(cell)}/fnf`),
  researchDeepInspection: (sessionId: string, id: string, cell: string, row: number) => request<ResearchDeepInspection>(`/api/projects/${sessionId}/research/plans/${id}/cells/${encodeURIComponent(cell)}/deep-inspection?source_row=${row}`),
  saveResearchDeepInspection: (sessionId: string, id: string, cell: string, row: number) => request<ResearchDeepInspection>("/api/projects/research/deep-inspection", {session_id: sessionId, experiment_id: id, cell, source_row: row}),
  researchExplanations: (sessionId: string, id: string, cell: string) => request<ResearchExplanation[]>(`/api/projects/${sessionId}/research/plans/${id}/cells/${encodeURIComponent(cell)}/explanations`),
  explainResearch: (sessionId: string, id: string, cell: string, row: number, method: string) => request<ResearchExplanation>("/api/projects/research/explain", {session_id: sessionId, experiment_id: id, cell, source_row: row, method}),
  exportResearch: (sessionId: string, id: string) => requestBlob("/api/projects/research/export", {session_id: sessionId, experiment_id: id}),
  health: () => request<{ status: string }>("/api/health"),
  getModelCatalog: () => request<ModelCatalogEntry[]>("/api/model-catalog"),
  getModels: () => request<ModelCapabilityContract[]>("/api/models"),
  getCapabilities: () => request<{ schema_version: number; models: ModelCapabilityContract[] }>("/api/capabilities"),
  getPluginCatalog: () => request<PluginDescriptor[]>("/api/plugins"),
  createProject: (path: string, name: string) =>
    request<ProjectSummary>("/api/projects", { path, name }),
  openProject: (path: string, readOnly = false) =>
    request<ProjectSummary>("/api/projects/open", {
      path,
      read_only: readOnly,
    }),
  saveProject: (sessionId: string) =>
    request<ProjectSummary>("/api/projects/save", { session_id: sessionId }),
  updateProjectMetadata: (sessionId: string, description: string) =>
    request<ProjectSummary>("/api/projects/metadata", {
      session_id: sessionId,
      description: description || null,
    }),
  closeProject: (sessionId: string) =>
    request<void>("/api/projects/close", { session_id: sessionId }),
  getProjectLineage: (sessionId: string) =>
    request<LineageGraph>(`/api/projects/${sessionId}/lineage`),
  getProjectIntegrity: (sessionId: string) =>
    request<ProjectIntegrityReport>(`/api/projects/${sessionId}/integrity`),
  listArtifacts: (sessionId: string) =>
    request<ArtifactRecord[]>(`/api/projects/${sessionId}/artifacts`),
  ingestTextArtifact: (sessionId: string, text: string) =>
    request<{ sha256: string }>("/api/projects/artifacts/text", {
      session_id: sessionId,
      text,
      original_name: "studio-note.txt",
    }),
  inspectCsv: (sessionId: string, csvText: string) =>
    request<{ profile: DatasetProfile }>("/api/projects/dataset/inspect", {
      session_id: sessionId,
      csv_text: csvText,
    }),
  inspectDatasetFile: (sessionId: string, filename: string, contentBase64: string) =>
    request<{ profile: DatasetProfile }>("/api/projects/dataset/import/inspect", {
      session_id: sessionId,
      filename,
      content_base64: contentBase64,
    }),
  confirmCsv: (
    sessionId: string,
    csvText: string,
    target: string,
    task: string,
    idColumns: string[],
    excludedColumns: string[] = [],
  ) =>
    request<DatasetConfirmation>("/api/projects/dataset/confirm", {
      session_id: sessionId,
      csv_text: csvText,
      target,
      task,
      id_columns: idColumns,
      excluded_columns: excludedColumns,
    }),
  importDataset: (
    sessionId: string,
    filename: string,
    contentBase64: string,
    target: string,
    task: string,
    idColumns: string[],
    excludedColumns: string[] = [],
  ) =>
    request<DatasetConfirmation>("/api/projects/dataset/import", {
      session_id: sessionId,
      filename,
      content_base64: contentBase64,
      target,
      task,
      id_columns: idColumns,
      excluded_columns: excludedColumns,
    }),
  createGeneralization: (
    sessionId: string,
    intendedUse: string,
    axis: string,
    options?: {
      supportedScope?: ScopeRule[];
      forbiddenScope?: ScopeRule[];
      requiredSubgroups?: ScopeRule[];
      unsupportedAction?: "BLOCK" | "REVIEW";
    },
  ) =>
    request<GeneralizationResponse>("/api/projects/generalization/contracts", {
      session_id: sessionId,
      intended_use: intendedUse,
      novelty_axes: [
        {
          axis,
          expected_future_relation: "unseen future data",
          evaluation_requirement: "hold out by declared axis",
        },
      ],
      supported_scope: options?.supportedScope ?? [],
      forbidden_scope: options?.forbiddenScope ?? [],
      required_subgroups: options?.requiredSubgroups ?? [],
      unsupported_action: options?.unsupportedAction ?? "BLOCK",
    }),
  getActiveGeneralization: (sessionId: string) =>
    request<GeneralizationResponse>(
      `/api/projects/${sessionId}/generalization/contracts/active`,
    ),
  getGeneralization: (sessionId: string, contractId: string) =>
    request<GeneralizationResponse>(
      `/api/projects/${sessionId}/generalization/contracts/${contractId}`,
    ),
  freezeGeneralization: (sessionId: string, contractId: string) =>
    request<GeneralizationResponse>(
      `/api/projects/generalization/contracts/${contractId}/freeze`,
      { session_id: sessionId },
    ),
  classifyGeneralizationScope: (
    sessionId: string,
    contractId: string,
    sampleMetadata: Record<string, unknown>,
  ) =>
    request<ScopeClassification>(
      `/api/projects/generalization/contracts/${contractId}/classify`,
      { session_id: sessionId, sample_metadata: sampleMetadata },
    ),
  getDatasetState: (sessionId: string) =>
    request<DatasetState>(`/api/projects/${sessionId}/dataset`),
  getTrainDatasetStatistics: (sessionId: string, kind: "split_id" | "run_id", id: string) =>
    request<TrainDatasetStatistics>(`/api/projects/${sessionId}/dataset/statistics?${kind}=${encodeURIComponent(id)}`),
  getDatasetFeatureRange: (sessionId: string, featureName: string) =>
    request<{ minimum: number; maximum: number }>(
      `/api/projects/${sessionId}/dataset/features/${encodeURIComponent(featureName)}/range`,
    ),
  createDefaultFis: (
    sessionId: string,
    name = "Risk FIS",
    inputColumns?: string[],
  ) =>
    request<FISSpec>("/api/projects/fis/default", {
      session_id: sessionId,
      name,
      input_columns: inputColumns ?? null,
    }),
  importMatlabFis: (sessionId: string, source: string) =>
    request<{ spec: FISSpec | null; issues: FISCompatibilityIssue[]; source_artifact_sha256: string | null }>(
      "/api/projects/fis/import/matlab",
      { session_id: sessionId, source },
    ),
  exportMatlabFis: (sessionId: string) =>
    requestText(`/api/projects/${sessionId}/fis/export/matlab`),
  getActiveFis: (sessionId: string) =>
    request<FISSpec>(`/api/projects/${sessionId}/fis/active`),
  getFisRevisions: (sessionId: string) =>
    request<FISSpec[]>(`/api/projects/${sessionId}/fis/revisions`),
  getCanonicalFisJson: (sessionId: string) =>
    requestText(`/api/projects/${sessionId}/fis/canonical.json`),
  getCanonicalFisYaml: (sessionId: string) =>
    requestText(`/api/projects/${sessionId}/fis/canonical.yaml`),
  saveFis: (sessionId: string, spec: FISSpec) =>
    request<FISSpec>("/api/projects/fis/save", { session_id: sessionId, spec }),
  refitSugenoConsequents: (sessionId: string, lockedRuleIds: string[], sourceExplanationId: string | null = null) =>
    request<ExpertCorrectionResult>("/api/projects/fis/expert-correction", {
      session_id: sessionId,
      locked_rule_ids: lockedRuleIds,
      source_explanation_id: sourceExplanationId,
    }),
  getLatestExpertCorrection: (sessionId: string) =>
    request<ExpertCorrectionRevision>(`/api/projects/${sessionId}/fis/expert-correction/latest`),
  getExpertCorrection: (sessionId: string, correctionId: string) =>
    request<ExpertCorrectionRevision>(`/api/projects/${sessionId}/fis/expert-correction/${correctionId}`),
  diagnoseFis: (sessionId: string, spec: FISSpec) =>
    request<Array<{ code: string; severity: string; message: string }>>(
      "/api/projects/fis/diagnostics",
      { session_id: sessionId, spec },
    ),
  evaluateFis: (
    sessionId: string,
    inputs: Record<string, number>,
    persistTrace = true,
  ) =>
    request<FISEvaluation>("/api/projects/fis/evaluate", {
      session_id: sessionId,
      inputs,
      persist_trace: persistTrace,
    }),
  getLatestFisTrace: async (sessionId: string): Promise<FISEvaluation> => ({
    evaluation: await request<FISEvaluation["evaluation"]>(
      `/api/projects/${sessionId}/fis/trace/latest`,
    ),
    trace_artifact_sha256: null,
  }),
  previewResponseSurface: (
    sessionId: string,
    spec: FISSpec,
    xVariable: string,
    yVariable: string,
    fixedInputs: Record<string, number>,
  ) =>
    request<ResponseSurface>("/api/projects/fis/response-surface", {
      session_id: sessionId,
      spec,
      x_variable: xVariable,
      y_variable: yVariable,
      fixed_inputs: fixedInputs,
    }),
  initializationCatalog: (session:string, settings:InitSettings) => request<InitCatalog>(initializationPath(session)+"/catalog",settings),
  initializationPreview: (session:string, draft:InitDraft) => request<{changes:NativePreview["changes"];changed_count:number}>(initializationPath(session)+"/preview",draft),
  saveInitialization: (session:string, draft:InitDraft) => request<InitReceipt>(initializationPath(session)+"/commit",draft),
  savedInitializations: (session:string, settings:InitSettings) => request<InitReceipt[]>(initializationPath(session)+"/saved",settings),
  initializationReceipt: (session:string, sha:string) => request<InitReceipt>(initializationPath(session)+"/artifacts/"+encodeURIComponent(sha)),
  startInitializedFit: (session:string, config:InitFitRequest) => request<ProductJob>(initializationPath(session)+"/fit",config),
  initializedJob: (session:string, job:string) => request<ProductJob>(initializationPath(session)+"/jobs/"+encodeURIComponent(job)),
  cancelInitializedFit: (session:string, job:string) => request<ProductJob>(initializationPath(session)+"/jobs/"+encodeURIComponent(job)+"/cancel",{}),
  runTraining: (
    sessionId: string,
    config: {
      model_kind?: string;
      adapter_key?: string | null;
      seed: number;
      split_seed?: number | null;
      training_seed?: number | null;
      split_contract_id?: string | null;
      rigor_profile?: "EXPLORATORY" | "CONFIRMATORY" | "HIGH_ASSURANCE_LIKE";
      normalization?: "none" | "standard" | "minmax";
      membership_kind?: "gaussian" | "sigmoid";
      max_epochs: number;
      learning_rate: number;
      batch_size: number;
      patience: number | null;
      validation_fraction: number;
      test_fraction: number;
      max_rules: number;
      n_estimators?: number;
      max_depth?: number | null;
      hidden_units?: number;
    },
  ) =>
    request<TrainingRun>("/api/projects/training/run", {
      session_id: sessionId,
      ...config,
    }),
  createSplitContract: (sessionId: string, config: { family: "RANDOM" | "GROUP" | "TEMPORAL" | "SITE_HOLDOUT" | "DEVICE_HOLDOUT" | "SPATIAL" | "REGIME"; split_seed: number; validation_fraction: number; test_fraction: number; group_column?: string | null; time_column?: string | null; site_column?: string | null; device_column?: string | null; spatial_column?: string | null; regime_column?: string | null }) =>
    request<SplitContract>("/api/projects/dataset/splits", { session_id: sessionId, ...config }),
  listSplitContracts: (sessionId: string) => request<SplitContract[]>(`/api/projects/${sessionId}/dataset/splits`),
  getSplitContract: (sessionId: string, splitId: string) =>
    request<SplitContract>(`/api/projects/${sessionId}/dataset/splits/${splitId}`),
  getTransformPipeline: (sessionId: string, pipelineId: string) =>
    request<TransformPipelineContract>(`/api/projects/${sessionId}/dataset/transforms/${pipelineId}`),
  getLeakageAudit: (sessionId: string, auditId: string) =>
    request<LeakageAuditReport>(`/api/projects/${sessionId}/dataset/leakage-audits/${auditId}`),
  getLatestTraining: (sessionId: string) =>
    request<TrainingRun>(`/api/projects/${sessionId}/training/latest`),
  getTrainingRuns: (sessionId: string) =>
    request<TrainingRun[]>(`/api/projects/${sessionId}/training/runs`),
  getTrainingRun: (sessionId: string, runId: string) =>
    request<TrainingRun>(`/api/projects/${sessionId}/training/runs/${runId}`),
  trainingFnf: (sessionId: string, runId: string) => request<ResearchFNF>(`/api/projects/${sessionId}/training/runs/${runId}/fnf`),
  getTrainingRunCapabilities: (sessionId: string, runId: string) =>
    request<RunCapabilityNegotiation>(`/api/projects/${sessionId}/training/runs/${runId}/capabilities`),
  createTreePath: (sessionId: string, runId: string, sample: Record<string, number>) =>
    request<TreePathEvidence>("/api/projects/training/tree-path", { session_id: sessionId, run_id: runId, sample }),
  getLatestTreePath: (sessionId: string) =>
    request<TreePathEvidence>(`/api/projects/${sessionId}/evidence/tree-path/latest`),
  getTreePath: (sessionId: string, evidenceId: string) =>
    request<TreePathEvidence>(`/api/projects/${sessionId}/evidence/tree-path/${evidenceId}`),
  createOcclusionExplanation: (sessionId: string, runId: string, sample: Record<string, number>) =>
    request<ExplanationContract>("/api/projects/evidence/explanations/occlusion", { session_id: sessionId, run_id: runId, sample }),
  createPosthocExplanation: (sessionId: string, runId: string, sample: Record<string, number>, method: string) =>
    request<ExplanationContract>("/api/projects/evidence/explanations", { session_id: sessionId, run_id: runId, sample, method }),
  startPosthocExplanationJob: (sessionId: string, runId: string, sample: Record<string, number>, method: string, executionBackendKey = "local_executor") =>
    request<ProductJob>("/api/projects/evidence/explanation-jobs", { session_id: sessionId, run_id: runId, sample, method, execution_backend_key: executionBackendKey }),
  getPosthocExplanationJob: (sessionId: string, jobId: string) =>
    request<ProductJob>(`/api/projects/${sessionId}/evidence/explanation-jobs/${jobId}`),
  cancelEvidenceJob: (sessionId: string, jobId: string) =>
    request<ProductJob>(`/api/projects/${sessionId}/evidence/jobs/${jobId}/cancel`, {}),
  listPosthocExplanationJobs: (sessionId: string) =>
    request<ProductJob[]>(`/api/projects/${sessionId}/evidence/explanation-jobs`),
  getLatestExplanation: (sessionId: string) =>
    request<ExplanationContract>(`/api/projects/${sessionId}/evidence/explanations/latest`),
  getExplanation: (sessionId: string, explanationId: string) =>
    request<ExplanationContract>(`/api/projects/${sessionId}/evidence/explanations/${explanationId}`),
  checkExplanation: (sessionId: string, explanationId: string, validatorKey = "native_explanation_validator") =>
    request<ExplanationCheck>("/api/projects/evidence/explanation-checks", { session_id: sessionId, explanation_id: explanationId, validator_key: validatorKey }),
  startExplanationCheckJob: (sessionId: string, explanationId: string, validatorKey = "native_explanation_validator", executionBackendKey = "local_executor") =>
    request<ProductJob>("/api/projects/evidence/explanation-check-jobs", { session_id: sessionId, explanation_id: explanationId, validator_key: validatorKey, execution_backend_key: executionBackendKey }),
  getLatestExplanationCheck: (sessionId: string) =>
    request<ExplanationCheck>(`/api/projects/${sessionId}/evidence/explanation-checks/latest`),
  getExplanationCheck: (sessionId: string, checkId: string) =>
    request<ExplanationCheck>(`/api/projects/${sessionId}/evidence/explanation-checks/${checkId}`),
  createBehaviorSpec: (sessionId: string, payload: Omit<BehaviorSpec, "spec_id" | "model_artifact_sha256" | "created_at">) =>
    request<BehaviorSpec>("/api/projects/evidence/behavior-specs", { session_id: sessionId, ...payload }),
  runBehaviorSpec: (sessionId: string, specId: string) =>
    request<BehaviorSpecResult>("/api/projects/evidence/behavior-specs/run", { session_id: sessionId, spec_id: specId }),
  getLatestBehaviorResult: (sessionId: string) =>
    request<BehaviorSpecResult>(`/api/projects/${sessionId}/evidence/behavior-specs/latest`),
  listBehaviorSpecs: (sessionId: string) =>
    request<BehaviorSpec[]>(`/api/projects/${sessionId}/evidence/behavior-specs`),
  getLatestBehaviorSpecResult: (sessionId: string) =>
    request<BehaviorSpecResult>(`/api/projects/${sessionId}/evidence/behavior-specs/latest`),
  listBehaviorResults: (sessionId: string) =>
    request<BehaviorSpecResult[]>(`/api/projects/${sessionId}/evidence/behavior-specs/results`),
  compareBehaviorResults: (sessionId: string, baselineResultId: string, candidateResultId: string) =>
    request<BehaviorRevisionComparison>("/api/projects/evidence/behavior-specs/compare", { session_id: sessionId, baseline_result_id: baselineResultId, candidate_result_id: candidateResultId }),
  listBehaviorRevisionComparisons: (sessionId: string) =>
    request<BehaviorRevisionComparison[]>(`/api/projects/${sessionId}/evidence/behavior-specs/comparisons`),
  createSelectivePolicy: (sessionId: string, evaluationId: string, confidenceCutoff: number, calibrationId: string | null, thresholdId: string | null) =>
    request<SelectivePredictionPolicy>("/api/projects/analyses/selective-policies", { session_id: sessionId, evaluation_id: evaluationId, confidence_cutoff: confidenceCutoff, calibration_id: calibrationId, threshold_id: thresholdId }),
  createStudyStabilityAnalysis: (sessionId: string, studyId: string, evaluationId: string | null, thresholdId: string | null, highConfidenceThreshold = .9, unstableAgreementThreshold = .8) =>
    request<StudyStabilityAnalysis>("/api/projects/analyses/stability", { session_id: sessionId, study_id: studyId, evaluation_id: evaluationId, threshold_id: thresholdId, high_confidence_threshold: highConfidenceThreshold, unstable_agreement_threshold: unstableAgreementThreshold }),
  listStudyStabilityAnalyses: (sessionId: string) => request<StudyStabilityAnalysis[]>(`/api/projects/${sessionId}/analyses/stability`),
  getStudyStabilityAnalysis: (sessionId: string, analysisId: string) => request<StudyStabilityAnalysis>(`/api/projects/${sessionId}/analyses/stability/${analysisId}`),
  createStabilityGatePolicy: (sessionId: string, analysisId: string, evaluationId: string, minConfidence: number, minAgreement: number, maxProbabilityStd: number, calibrationId: string | null = null) =>
    request<StabilityGatePolicy>("/api/projects/analyses/stability-policies", { session_id: sessionId, analysis_id: analysisId, evaluation_id: evaluationId, min_confidence: minConfidence, min_class_agreement: minAgreement, max_probability_std: maxProbabilityStd, calibration_id: calibrationId }),
  listStabilityGatePolicies: (sessionId: string) => request<StabilityGatePolicy[]>(`/api/projects/${sessionId}/analyses/stability-policies`),
  getStabilityGatePolicy: (sessionId: string, policyId: string) => request<StabilityGatePolicy>(`/api/projects/${sessionId}/analyses/stability-policies/${policyId}`),
  applyStabilityGatePolicy: (sessionId: string, policyId: string, sample: Record<string, number>, metadata: Record<string, unknown> = {}, generalizationContractId: string | null = null) => request<StabilityGateApplication>("/api/projects/analyses/stability-policies/apply", { session_id: sessionId, policy_id: policyId, sample, metadata, generalization_contract_id: generalizationContractId }),
  getLatestSelectivePolicy: (sessionId: string) =>
    request<SelectivePredictionPolicy>(`/api/projects/${sessionId}/analyses/selective-policies/latest`),
  getLatestSelectivePolicyForBinding: (sessionId: string, evaluationId: string, confidenceCutoff: number, calibrationId: string | null, thresholdId: string) => {
    const params = new URLSearchParams({ evaluation_id: evaluationId, confidence_cutoff: String(confidenceCutoff), threshold_id: thresholdId });
    if (calibrationId !== null) params.set("calibration_id", calibrationId);
    return request<SelectivePredictionPolicy>(`/api/projects/${sessionId}/analyses/selective-policies/by-binding/latest?${params.toString()}`);
  },
  getSelectivePolicy: (sessionId: string, policyId: string) => request<SelectivePredictionPolicy>(`/api/projects/${sessionId}/analyses/selective-policies/${policyId}`),
  applySelectivePolicy: (sessionId: string, policyId: string, sample: Record<string, number>, metadata: Record<string, unknown> = {}, generalizationContractId: string | null = null) =>
    request<{ policy_id: string; probability: number; predicted_label: number; confidence: number; disposition: "ACCEPT" | "REVIEW" | "OUT_OF_SCOPE"; scope_disposition: string; reasons: string[] }>("/api/projects/analyses/selective-policies/apply", { session_id: sessionId, policy_id: policyId, sample, metadata, generalization_contract_id: generalizationContractId }),
  runConditionMonitoringDemo: (sessionId: string, telemetry: Record<string, number>, policyId: string | null, generalizationContractId: string | null) => request<ConditionMonitoringDemo>("/api/projects/evidence/condition-monitoring-demo", { session_id: sessionId, telemetry, policy_id: policyId, generalization_contract_id: generalizationContractId }),
  getLatestConditionMonitoringDemo: (sessionId: string) => request<ConditionMonitoringDemo>(`/api/projects/${sessionId}/evidence/condition-monitoring-demo/latest`),
  listExplanations: (sessionId: string) => request<ExplanationContract[]>(`/api/projects/${sessionId}/evidence/explanations`),
  createExplanationReproducibility: (sessionId: string, explanationIds: string[]) =>
    request<ExplanationReproducibilityAnalysis>("/api/projects/evidence/explanation-reproducibility", { session_id: sessionId, explanation_ids: explanationIds }),
  getLatestExplanationReproducibility: (sessionId: string) => request<ExplanationReproducibilityAnalysis>(`/api/projects/${sessionId}/evidence/explanation-reproducibility/latest`),
  getExplanationReproducibility: (sessionId: string, analysisId: string) => request<ExplanationReproducibilityAnalysis>(`/api/projects/${sessionId}/evidence/explanation-reproducibility/${analysisId}`),
  runExhaustiveLab: (sessionId: string, kind: ExhaustiveLabResult["kind"], runId: string | null, gridPoints = 3, maxStates = 10000) => request<ExhaustiveLabResult>("/api/projects/evidence/exhaustive-lab", { session_id: sessionId, kind, run_id: runId, grid_points: gridPoints, max_states: maxStates }),
  getLatestExhaustiveLab: (sessionId: string) => request<ExhaustiveLabResult>(`/api/projects/${sessionId}/evidence/exhaustive-lab/latest`),
  getExhaustiveLabResult: (sessionId: string, resultId: string) => request<ExhaustiveLabResult>(`/api/projects/${sessionId}/evidence/exhaustive-lab/${resultId}`),
  createAssuranceCase: (sessionId: string) => request<AssuranceCase>("/api/projects/evidence/assurance-cases", { session_id: sessionId }),
  startAssuranceCaseJob: (sessionId: string, executionBackendKey = "local_executor") => request<ProductJob>("/api/projects/evidence/assurance-jobs", { session_id: sessionId, execution_backend_key: executionBackendKey }),
  getLatestAssuranceCase: (sessionId: string) => request<AssuranceCase>(`/api/projects/${sessionId}/evidence/assurance-cases/latest`),
  getAssuranceCase: (sessionId: string, assuranceId: string) => request<AssuranceCase>(`/api/projects/${sessionId}/evidence/assurance-cases/${assuranceId}`),
  exportVerificationBundle: (sessionId: string) => request<{ path: string; sha256: string; entry_count: number }>("/api/projects/evidence/verification-bundles", { session_id: sessionId }),
  getVerificationBundle: (sessionId: string, bundleId: string) => request<VerificationBundle>(`/api/projects/${sessionId}/evidence/verification-bundles/${bundleId}`),
  downloadVerificationBundle: (sessionId: string, bundleId: string) => requestBlob(`/api/projects/${sessionId}/evidence/verification-bundles/${bundleId}/download`),
  startVerificationBundleJob: (sessionId: string, executionBackendKey = "local_executor") => request<ProductJob>("/api/projects/evidence/verification-bundle-jobs", { session_id: sessionId, execution_backend_key: executionBackendKey }),
  validateVerificationBundle: (path: string) => request<VerificationBundleValidation>("/api/verification-bundles/validate", { path }),
  runMultiSeedStudy: (
    sessionId: string,
    config: {
      name: string;
      model_kind: string;
      adapter_key?: string | null;
      seeds: number[];
      randomness_protocol?: "LEGACY_COMBINED" | "TRAINING_VARIABILITY" | "SPLIT_VARIABILITY" | "COMBINED_VARIABILITY";
      split_seed?: number | null;
      training_seed?: number | null;
      selection_metric: string;
      normalization?: "none" | "standard" | "minmax";
      membership_kind?: "gaussian" | "sigmoid";
      max_epochs: number;
      learning_rate: number;
      batch_size: number;
      patience: number | null;
      validation_fraction: number;
      test_fraction: number;
      max_rules: number;
      n_estimators?: number;
      max_depth?: number | null;
      hidden_units?: number;
    },
  ) =>
    request<TrainingStudy>("/api/projects/training/studies", {
      session_id: sessionId,
      ...config,
    }),
  getLatestTrainingStudy: (sessionId: string) =>
    request<TrainingStudy>(`/api/projects/${sessionId}/training/studies/latest`),
  getTrainingStudy: (sessionId: string, studyId: string) =>
    request<TrainingStudy>(`/api/projects/${sessionId}/training/studies/${studyId}`),
  getRuntimeBackends: () => request<ExecutionBackendDescriptor[]>("/api/runtime/backends"),
  getRuntimeExplainers: () => request<RuntimeExplainerDescriptor[]>("/api/runtime/explainers"),
  getRuntimeValidators: () => request<RuntimeValidatorDescriptor[]>("/api/runtime/validators"),
  startStudyJob: (sessionId: string, config: { client_request_id?: string; name: string; model_kind: string; adapter_key?: string | null; seeds: number[]; randomness_protocol?: "LEGACY_COMBINED" | "TRAINING_VARIABILITY" | "SPLIT_VARIABILITY" | "COMBINED_VARIABILITY"; split_seed?: number | null; training_seed?: number | null; split_contract_id?: string | null; execution_backend_key?: string; selection_metric: string; normalization?: "none" | "standard" | "minmax"; membership_kind?: "gaussian" | "sigmoid"; max_epochs: number; learning_rate: number; batch_size: number; patience: number | null; validation_fraction: number; test_fraction: number; max_rules: number; n_estimators?: number; max_depth?: number | null; hidden_units?: number }) =>
    request<StudyJob>("/api/projects/training/study-jobs", { session_id: sessionId, ...config }),
  getStudyJob: (sessionId: string, jobId: string) =>
    request<StudyJob>(`/api/projects/${sessionId}/training/study-jobs/${jobId}`),
  listStudyJobs: (sessionId: string) =>
    request<StudyJob[]>(`/api/projects/${sessionId}/training/study-jobs`),
  cancelStudyJob: (sessionId: string, jobId: string) =>
    request<StudyJob>(`/api/projects/${sessionId}/training/study-jobs/${jobId}/cancel`, {}),
  resumeStudyJob: (sessionId: string, jobId: string) =>
    request<StudyJob>(`/api/projects/${sessionId}/training/study-jobs/${jobId}/resume`, {}),
  createAnalysisEvaluation: (sessionId: string, runId: string) =>
    request<AnalysisEvaluation>("/api/projects/analyses/evaluations", {
      session_id: sessionId,
      run_id: runId,
    }),
  getLatestAnalysisEvaluation: (sessionId: string) =>
    request<AnalysisEvaluation>(`/api/projects/${sessionId}/analyses/evaluations/latest`),
  getLatestAnalysisEvaluationForRun: (sessionId: string, runId: string) =>
    request<AnalysisEvaluation>(`/api/projects/${sessionId}/analyses/evaluations/by-run/${runId}/latest`),
  getAnalysisEvaluation: (sessionId: string, evaluationId: string) =>
    request<AnalysisEvaluation>(`/api/projects/${sessionId}/analyses/evaluations/${evaluationId}`),
  fitAnalysisCalibration: (sessionId: string, evaluationId: string) =>
    request<CalibrationTransform>("/api/projects/analyses/calibrations", {
      session_id: sessionId,
      evaluation_id: evaluationId,
    }),
  getLatestAnalysisCalibration: (sessionId: string) =>
    request<CalibrationTransform>(`/api/projects/${sessionId}/analyses/calibrations/latest`),
  getLatestAnalysisCalibrationForEvaluation: (sessionId: string, evaluationId: string) =>
    request<CalibrationTransform>(`/api/projects/${sessionId}/analyses/calibrations/by-evaluation/${evaluationId}/latest`),
  getAnalysisCalibration: (sessionId: string, calibrationId: string) =>
    request<CalibrationTransform>(`/api/projects/${sessionId}/analyses/calibrations/${calibrationId}`),
  selectAnalysisThreshold: (sessionId: string, evaluationId: string, calibrationId?: string | null) =>
    request<DecisionThresholdPolicy>("/api/projects/analyses/thresholds", {
      session_id: sessionId,
      evaluation_id: evaluationId,
      calibration_id: calibrationId ?? null,
      objective: "f1",
    }),
  getLatestAnalysisThreshold: (sessionId: string) =>
    request<DecisionThresholdPolicy>(`/api/projects/${sessionId}/analyses/thresholds/latest`),
  getLatestAnalysisThresholdForEvaluation: (sessionId: string, evaluationId: string, calibrationId: string | null) => {
    const params = calibrationId === null
      ? "calibration_source=raw"
      : `calibration_source=calibrated&calibration_id=${encodeURIComponent(calibrationId)}`;
    return request<DecisionThresholdPolicy>(`/api/projects/${sessionId}/analyses/thresholds/by-evaluation/${evaluationId}/latest?${params}`);
  },
  getAnalysisThreshold: (sessionId: string, thresholdId: string) =>
    request<DecisionThresholdPolicy>(`/api/projects/${sessionId}/analyses/thresholds/${thresholdId}`),
  evaluateFinalTest: (sessionId: string, evaluationId: string, calibrationId?: string | null, thresholdId?: string | null, selectivePolicyId?: string | null, stabilityGatePolicyId?: string | null) =>
    request<FinalTestEvaluation>("/api/projects/analyses/final-test", {
      session_id: sessionId,
      evaluation_id: evaluationId,
      calibration_id: calibrationId ?? null,
      threshold_id: thresholdId ?? null,
      selective_policy_id: selectivePolicyId ?? null,
      stability_gate_policy_id: stabilityGatePolicyId ?? null,
    }),
  getLatestFinalTestEvaluation: (sessionId: string) =>
    request<FinalTestEvaluation>(`/api/projects/${sessionId}/analyses/final-test/latest`),
  getFinalTestEvaluation: (sessionId: string, finalTestId: string) =>
    request<FinalTestEvaluation>(`/api/projects/${sessionId}/analyses/final-test/${finalTestId}`),
  createAnalysisComparison: (sessionId: string, runIds: string[], includeActiveFis = false, expectedFisId: string | null = null, expectedFisSemanticHash: string | null = null) =>
    request<AnalysisComparison>("/api/projects/analyses/comparisons", {
      session_id: sessionId,
      run_ids: runIds,
      include_active_fis: includeActiveFis,
      expected_fis_id: expectedFisId,
      expected_fis_semantic_hash: expectedFisSemanticHash,
    }),
  getLatestAnalysisComparison: (sessionId: string) =>
    request<AnalysisComparison>(`/api/projects/${sessionId}/analyses/comparisons/latest`),
  getAnalysisComparison: (sessionId: string, comparisonId: string) =>
    request<AnalysisComparison>(`/api/projects/${sessionId}/analyses/comparisons/${comparisonId}`),
  createSliceAnalysis: (sessionId: string, evaluationId: string, metric: string | null, definitions: SliceDefinition[]) =>
    request<SliceAnalysis>("/api/projects/analyses/slices", { session_id: sessionId, evaluation_id: evaluationId, metric, definitions }),
  getLatestSliceAnalysis: (sessionId: string) =>
    request<SliceAnalysis>(`/api/projects/${sessionId}/analyses/slices/latest`),
  getSliceAnalysis: (sessionId: string, analysisId: string) =>
    request<SliceAnalysis>(`/api/projects/${sessionId}/analyses/slices/${analysisId}`),
};

export type TrainDatasetStatistics = {
  scope: "TRAIN";
  dataset_fingerprint: string; dataset_artifact_sha256: string; split_identity: string;
  split_id: string | null; run_id: string | null; train_identity_hash: string; row_count: number;
  features: Array<{ name: string; dtype: string; numeric: boolean; missing_count: number; nonfinite_count: number;
    observed_count: number; unique_count: number; mean: number | null; std: number | null;
    minimum: number | null; q1: number | null; median: number | null; q3: number | null; maximum: number | null }>;
  numeric_columns: string[]; correlation: Array<Array<number | null>>; pair_counts: number[][];
};

export type DatasetState = {
  profile: DatasetProfile;
  contract: DatasetConfirmation["contract"];
  audit: DatasetConfirmation["audit"];
  preview: Array<Record<string, unknown>>;
};

export type SplitContract = {
  split_id: string;
  dataset_fingerprint: string;
  dataset_artifact_sha256: string;
  family: "RANDOM" | "GROUP" | "TEMPORAL" | "SITE_HOLDOUT" | "DEVICE_HOLDOUT" | "SPATIAL" | "REGIME";
  split_seed: number;
  validation_fraction: number;
  test_fraction: number;
  group_column: string | null;
  time_column: string | null;
  site_column: string | null;
  device_column: string | null;
  spatial_column: string | null;
  regime_column: string | null;
  role_source_rows: Record<"train" | "validation" | "test", number[]>;
  role_identity_hashes: Record<"train" | "validation" | "test", string>;
  split_identity: string;
  scientific_note: string;
};

export type TransformPipelineContract = {
  schema_version: number;
  pipeline_id: string;
  dataset_fingerprint: string;
  split_contract_id: string | null;
  feature_order: string[];
  steps: Array<{
    step_type: string;
    parameters: Record<string, unknown>;
    fit_role: "TRAIN";
    input_columns: string[];
    output_columns: string[];
    artifact_identity: string | null;
    version: string;
  }>;
  preprocessing_artifact_sha256: string;
  fit_role: "TRAIN";
  pipeline_identity: string;
  scientific_note: string;
};

export type LeakageAuditReport = {
  schema_version: number;
  audit_id: string;
  dataset_fingerprint: string;
  rigor_profile: "EXPLORATORY" | "CONFIRMATORY" | "HIGH_ASSURANCE_LIKE";
  split_contract_id: string | null;
  transform_pipeline_id: string | null;
  status: "PASS" | "WARN" | "FAIL";
  findings: Array<{
    code: string;
    severity: string;
    scope: string;
    evidence: Record<string, unknown>;
    remediation: string;
    check_version: string;
  }>;
  scientific_note: string;
};

export type TrainingStudy = {
  study_id: string;
  name: string;
  model_kind: TrainingRun["model_kind"];
  task: "regression" | "binary_classification";
  selection_metric: string;
  selection_split: "validation";
  selection_rule: "min" | "max";
  seed_runs: TrainingRun[];
  selected_run_id: string;
  selection_reason: string;
  randomness_protocol: "LEGACY_COMBINED" | "TRAINING_VARIABILITY" | "SPLIT_VARIABILITY" | "COMBINED_VARIABILITY";
  split_seed: number | null;
  training_seeds: number[];
  adapter_key?: string | null;
  adapter_version?: string | null;
  adapter_provider?: string | null;
};

export type StudyJob = {
  dataset_fingerprint?: string;
  job_id: string;
  client_request_id?: string | null;
  name: string;
  model_kind: TrainingRun["model_kind"];
  adapter_key?: string | null;
  adapter_version?: string | null;
  adapter_provider?: string | null;
  selection_metric: string;
  status: "QUEUED" | "RUNNING" | "SUCCEEDED" | "FAILED" | "CANCELLED";
  cancel_requested: boolean;
  seed_states: Array<{ seed: number; split_seed?: number | null; training_seed?: number | null; status: "QUEUED" | "RUNNING" | "SUCCEEDED" | "FAILED" | "CANCELLED"; run_id: string | null; runtime_seconds: number | null; error: string | null }>;
  study_id: string | null;
  error: string | null;
  execution_backend: "LOCAL";
  execution_backend_key?: string | null;
  execution_backend_version?: string | null;
  execution_backend_provider?: string | null;
  execution_config: Record<string, number | string | boolean | null>;
  recovery_count: number;
  recovery_note: string | null;
};

export type ExpertTrainingProgress = {
  requested_epochs: number;
  effective_config: ExpertFineTuneConfig;
  completed_epochs: number;
  best_epoch: number;
  history: {epoch: number; train_loss: number; validation_loss: number; best_epoch: number}[];
  summary: NonNullable<ExpertRevision["fine_tuning_summary"]> | null;
};

export type ProductJob = {
  expert_training_progress?: ExpertTrainingProgress | null;
  schema_version: number;
  job_id: string;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  progress: number;
  message: string | null;
  request: Record<string, unknown>;
  output: Record<string, string>;
  error: string | null;
  log: string[];
  execution_backend_key: string | null;
  execution_backend_version: string | null;
  execution_backend_provider: string | null;
};

export type AnalysisEvaluation = {
  schema_version: number;
  evaluation_id: string;
  created_at: string;
  run_id: string;
  task: "regression" | "binary_classification";
  target: string;
  model_kind: string | null;
  model_artifact_sha256: string | null;
  dataset_fingerprint: string | null;
  dataset_artifact_sha256: string | null;
  preprocessing_identity: string | null;
  preprocessing_artifact_sha256: string | null;
  split: "validation";
  test_status: "LOCKED_NOT_EVALUATED";
  metrics: Record<string, number>;
  prediction_preview: TrainingRun["prediction_preview"];
  validation_row_count: number;
  confusion_matrix: TrainingRun["confusion_matrix"];
  calibration: {
    method: "validation_reliability_bins" | "platt_scaling";
    fit_scope: "not_fitted" | "validation_only";
    status: "DESCRIPTIVE_NOT_CALIBRATED" | "FITTED_VALIDATION_ONLY";
    bin_count: number;
    parameters: Record<string, number>;
    fit_sample_identity: string | null;
  };
  calibration_bins: TrainingRun["calibration"];
  roc_curve: Array<{ x: number; y: number; threshold: number | null }>;
  precision_recall_curve: Array<{ x: number; y: number; threshold: number | null }>;
  threshold: { selected_threshold: number } | null;
  scientific_note: string;
};

export type CalibrationTransform = {
  schema_version: number;
  calibration_id: string;
  created_at: string;
  evaluation_id: string;
  run_id: string;
  method: "platt_scaling";
  source_split: "validation";
  test_status: "LOCKED_NOT_EVALUATED";
  input_kind: "model_logit";
  fit_sample_count: number;
  fit_sample_identity: string;
  coefficient: number;
  intercept: number;
  brier_before: number;
  brier_after: number;
  ece_before: number;
  ece_after: number;
  calibration_bins: TrainingRun["calibration"];
  predictions: Array<{
    row: number;
    source_row?: number | null;
    target: number;
    raw_probability: number;
    calibrated_probability: number;
  }>;
  scientific_note: string;
};

export type DecisionThresholdPolicy = {
  schema_version: number;
  threshold_id: string;
  created_at: string;
  evaluation_id: string;
  run_id: string;
  calibration_id: string | null;
  source_split: "validation";
  test_status: "LOCKED_NOT_EVALUATED";
  objective: "f1";
  probability_source: "raw" | "calibrated";
  candidate_rule: string;
  selected_threshold: number;
  selection_result: number;
  fit_sample_identity: string;
  metrics: Record<string, number>;
  confusion_matrix: NonNullable<TrainingRun["confusion_matrix"]>;
  decisions: Array<{
    row: number;
    target: number;
    probability: number;
    predicted_label: number;
  }>;
  scientific_note: string;
};

export type FinalTestEvaluation = {
  schema_version: number;
  final_test_id: string;
  created_at: string;
  run_id: string;
  evaluation_id: string;
  task: "regression" | "binary_classification";
  target: string;
  model_kind: string;
  model_artifact_sha256: string;
  dataset_fingerprint: string;
  dataset_artifact_sha256: string;
  preprocessing_identity: string;
  split: "test";
  status: "FINAL_TEST_EVALUATED";
  calibration_id: string | null;
  threshold_id: string | null;
  selective_policy_id: string | null;
  stability_gate_policy_id: string | null;
  probability_source: "not_applicable" | "raw" | "calibrated";
  decision_threshold: number | null;
  metrics: Record<string, number>;
  prediction_rows: TrainingRun["prediction_preview"];
  test_row_count: number;
  confusion_matrix: TrainingRun["confusion_matrix"];
  calibration_bins: TrainingRun["calibration"];
  roc_curve: Array<{ x: number; y: number; threshold: number | null }>;
  precision_recall_curve: Array<{ x: number; y: number; threshold: number | null }>;
  test_sample_identity: string;
  test_case_identity: string | null;
  policy_identity: string;
  policy_frozen_at: string | null;
  dataset_test_unlock_at: string | null;
  scientific_note: string;
};

export type AnalysisComparison = {
  schema_version: number;
  comparison_id: string;
  created_at: string;
  task: "regression" | "binary_classification";
  target: string;
  split: "validation";
  run_ids: string[];
  dataset_fingerprint: string | null;
  validation_alignment: "same_cases" | "mixed_cases" | "unknown";
  validation_sample_identities: Record<string, string>;
  fis_id: string | null;
  fis_semantic_hash: string | null;
  metric_rows: Array<Record<string, string | number>>;
  candidate_suggestion?: {
    run_id: string;
    model_kind: string;
    metric: "f1" | "rmse";
    direction: "max" | "min";
    value: number;
    candidate_count: number;
    tie_break: "lowest_run_id";
  } | null;
  scientific_note: string;
};

export type SliceDefinition = {
  name: string;
  kind: "categorical" | "numeric_range" | "group" | "temporal" | "manual";
  field?: string | null;
  values?: Array<string | number>;
  minimum?: number | null;
  maximum?: number | null;
  start?: string | null;
  end?: string | null;
  source_rows?: number[];
};

export type SliceAnalysis = {
  schema_version: number;
  analysis_id: string;
  created_at: string;
  evaluation_id: string;
  run_id: string;
  dataset_fingerprint: string;
  generalization_contract_id: string | null;
  source_split: "validation";
  test_status: "LOCKED_NOT_EVALUATED";
  metric: string;
  definitions: SliceDefinition[];
  results: Array<{
    name: string;
    kind: string;
    n: number;
    metric: string;
    value: number | null;
    overall_value: number;
    delta_vs_overall: number | null;
    status: "OK" | "WARN" | "EMPTY";
    warning: string | null;
    scope_disposition: "ALLOW" | "REVIEW" | "BLOCK" | "UNDECLARED" | "EMPTY";
    scope_reasons: string[];
  }>;
  scientific_note: string;
};

export type TreePathEvidence = {
  evidence_id: string;
  run_id: string;
  model_artifact_sha256: string;
  preprocessing_identity: string;
  input_sample: Record<string, number>;
  steps: Array<{ node_id: number; feature_name: string; threshold: number; value: number; decision: "left" | "right" }>;
  leaf_id: number;
  prediction: number;
  class_probabilities: Record<string, number> | null;
  label: "EXACT TREE EXECUTION PATH";
};

export type ExplanationContract = {
  explainer_key?: string | null;
  schema_version: number;
  explanation_id: string;
  created_at: string;
  run_id: string;
  model_kind: TrainingRun["model_kind"];
  model_artifact_sha256: string;
  preprocessing_identity: string | null;
  sample_identity: string | null;
  reference_identity: string | null;
  sample: Record<string, number>;
  target: string;
  scope: "local_sample";
  family: "occlusion" | "integrated_gradients" | "gradient_shap" | "shap" | "tree_shap";
  method: "train_reference_occlusion" | "integrated_gradients_train_reference" | "gradient_shap_train_background" | "permutation_shap_train_background" | "tree_shap_train_background";
  epistemic_category: "POST-HOC ATTRIBUTION";
  exactness: "post_hoc";
  prediction: number;
  output_space: "prediction" | "probability" | "raw_score";
  base_value: number | null;
  completeness_error: number | null;
  reference_definition: string;
  feature_representation: string;
  assumptions: string[];
  limitations: string[];
  attributions: Array<{
    feature: string;
    observed_value: number;
    reference_value: number;
    attribution: number;
    occluded_prediction: number | null;
  }>;
  scientific_note: string;
};

export type ExplanationCheck = {
  schema_version: number;
  check_id: string;
  created_at: string;
  explanation_id: string;
  run_id: string;
  status: "PASSED_AVAILABLE_CHECKS" | "WARNING" | "FAILED";
  validator_key?: string | null;
  checks: Array<{ name: string; category: "provenance_identity" | "replay_integrity" | "quantitative_quality" | "claim_boundary"; validator_key: string; applicability: "APPLICABLE" | "NOT_APPLICABLE" | "NOT_AVAILABLE"; status: "PASS" | "WARN" | "FAIL" | "N/A"; detail: string }>;
  scientific_note: string;
};

export type ExpertCorrectionRevision = {
  schema_version: number;
  correction_id: string;
  created_at: string;
  fis_id: string;
  source_semantic_hash: string;
  result_semantic_hash: string;
  dataset_fingerprint: string;
  target: string;
  split_seed: number;
  validation_fraction: number;
  test_fraction: number;
  train_row_count: number;
  skipped_row_count: number;
  locked_rule_ids: string[];
  fitted_rule_ids: string[];
  source_explanation_id: string | null;
  train_rmse_before: number;
  train_rmse_after: number;
  validation_row_count: number;
  validation_rmse_before: number | null;
  validation_rmse_after: number | null;
  fit_method: string;
  test_status: string;
  scientific_note: string;
};

export type ExpertCorrectionResult = {
  correction: ExpertCorrectionRevision;
  fis: FISSpec;
};

export type MembershipFunction = {
  name: string;
  kind:
    | "triangular"
    | "trapezoidal"
    | "gaussian"
    | "bell"
    | "sigmoid"
    | "s_shape"
    | "z_shape"
    | "pi_shape";
  parameters: number[];
  locked?: boolean;
};
export type FuzzyVariable = {
  name: string;
  minimum: number;
  maximum: number;
  terms: MembershipFunction[];
  role: "input" | "output";
  dataset_feature: string | null;
  units: string | null;
  locked: boolean;
};
export type FISCompatibilityIssue = {
  source_construct: string;
  ruflex_construct: string | null;
  semantic_consequence: string;
  severity: string;
  status: "SUPPORTED" | "CONVERTED" | "APPROXIMATED" | "UNSUPPORTED" | "DROPPED";
};
export type FuzzyRule = {
  rule_id: string;
  name: string;
  clauses: Array<{ variable: string; term: string }>;
  connector: "and" | "or";
  output_term: string;
  weight: number;
  enabled: boolean;
  sugeno_consequent: SugenoConsequent | null;
};
export type SugenoConsequent = {
  kind: "constant" | "linear";
  constant: number | null;
  coefficients: Record<string, number>;
  intercept: number;
};
export type FISSpec = {
  schema_version: number;
  fis_id: string;
  name: string;
  system_type: "mamdani" | "sugeno";
  inputs: FuzzyVariable[];
  output: FuzzyVariable;
  rules: FuzzyRule[];
  operators: {
    and_operator: "min" | "product" | "lukasiewicz" | "hamacher" | "einstein";
    or_operator:
      "max" | "probabilistic_sum" | "bounded_sum" | "hamacher" | "einstein";
    implication: "min" | "product";
    aggregation:
      "max" | "probabilistic_sum" | "bounded_sum" | "hamacher" | "einstein";
    defuzzification: "centroid";
    centroid_resolution: number;
    centroid_sampling: "inclusive_nodes" | "midpoint_cells";
  };
  semantic_hash: string | null;
};
export type FISTrace = {
  fis_id: string;
  semantic_hash: string;
  input_values: Record<string, number>;
  memberships: Array<{
    variable: string;
    value: number;
    memberships: Record<string, number>;
  }>;
  rules: Array<{
    rule_id: string;
    name: string;
    enabled: boolean;
    connector: string;
    clause_values: Record<string, number>;
    firing_strength: number;
    weight: number;
    weighted_firing_strength: number;
    output_term: string;
    consequent_value: number | null;
  }>;
  output_grid: number[];
  aggregated_membership: number[];
  defuzzification: "centroid";
  output_domain: [number, number] | null;
  centroid_resolution: number | null;
  centroid_sampling: "inclusive_nodes" | "midpoint_cells" | null;
  centroid_dx: number | null;
  centroid_sample_count: number | null;
  final_output: number;
  reconstruction_output: number;
  reconstruction_error: number;
  inference_kind: "mamdani" | "sugeno";
};
export type FISEvaluation = {
  evaluation: { output_name: string; output: number; trace: FISTrace };
  trace_artifact_sha256: string | null;
};
export type ResponseSurface = {
  fis_id: string;
  semantic_hash: string;
  x_variable: string;
  y_variable: string;
  fixed_inputs: Record<string, number>;
  resolution: number;
  samples: Array<{ x: number; y: number; output: number | null }>;
};

export type TrainingEpochPoint = {
  epoch: number;
  train_loss: number;
  validation_loss: number | null;
  train_metrics: Record<string, number>;
  validation_metrics: Record<string, number> | null;
};
export type TrainingRun = {
  schema_version: number;
  run_id: string;
  created_at: string;
  status: "succeeded";
  model_kind: string;
  adapter_key?: string | null;
  adapter_version?: string | null;
  adapter_provider?: string | null;
  task: "regression" | "binary_classification";
  target: string;
  dataset_fingerprint: string | null;
  dataset_artifact_sha256: string | null;
  feature_columns: string[];
  seed: number;
  split_seed: number | null;
  training_seed: number | null;
  randomness_protocol: string;
  max_epochs: number;
  learning_rate: number;
  batch_size: number;
  patience: number | null;
  split: {
    family: string;
    seed: number;
    split_seed: number | null;
    split_identity: string | null;
    split_contract_id?: string | null;
    group_column?: string | null;
    role_identity_hashes?: Record<string, string>;
    validation_fraction: number;
    test_fraction: number;
    train_count: number;
    validation_count: number;
    test_count: number;
    preprocessing_fit_scope: "train_only";
    test_status: "LOCKED_NOT_EVALUATED";
  };
  model_spec: Record<string, unknown>;
  declared_training_config?: {
    schema_version: number;
    model_kind: string;
    adapter_key: string | null;
    adapter_version: string | null;
    parameters: Record<string, unknown>;
  } | null;
  normalization: Record<string, unknown>;
  preprocessing_artifact_sha256: string | null;
  initialization_artifact_sha256?: string | null;
  initialization_state_sha256?: string | null;
  transform_pipeline_id?: string | null;
  leakage_audit_id?: string | null;
  training_summary: {
    source: string;
    epochs_ran?: number;
    best_epoch?: number;
    monitor_name?: string;
    best_monitor_value?: number;
    train_loss?: number;
    train_metrics?: Record<string, number>;
    validation_loss?: number | null;
    validation_metrics: Record<string, number> | null;
    history?: TrainingEpochPoint[];
  };
  trajectory: TrainingEpochPoint[];
  validation_metrics: Record<string, number>;
  prediction_preview: Array<{
    row: number;
    source_row: number | null;
    row_identity: string | null;
    target: number;
    prediction: number;
    probability: number | null;
    calibrated_probability?: number | null;
    predicted_label: number | null;
    residual: number | null;
  }>;
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  } | null;
  calibration: Array<{
    lower: number;
    upper: number;
    count: number;
    mean_probability: number;
    observed_positive_rate: number;
  }>;
  model_artifact_sha256: string;
  runtime_seconds: number;
  evaluation_split: "validation";
  scientific_note: string;
};

export type ResearchKind = "linear_regression" | "decision_tree" | "random_forest" | "gradient_boosting" | "flat_neuro_fuzzy" | "mlp" | "deep_fuzzy_feature_learning";
export type DeepDecisionMode = "final_only" | "all_stages" | "raw_and_final" | "raw_and_all_stages";
export type ResearchVariant = {membership_kind?: "gaussian" | "sigmoid"; name: string; model_kind: ResearchKind; seeds: number[]; adapter_key?: string | null; adapter_version?: string | null; max_depth: number | null; n_estimators: number; learning_rate: number; max_epochs: number; batch_size: number; patience: number; hidden_units: number; max_rules: number; rule_generation_mode: "prototype" | "prototype_coverage"; hidden_stages?: number; group_size?: number; concepts_per_block?: number; max_rule_arity?: number; decision_input_mode?: DeepDecisionMode};
export type ResearchPlan = {name: string; split_id: string; normalization: "standard" | "minmax" | "none"; variants: ResearchVariant[]};
export type ResearchJob = Omit<ProductJob, "request"> & {request: {plan: ResearchPlan; dataset: DatasetState["contract"]; split_identity: string; split_counts: Record<string,number>; split_family: string; split_seed: number; group_column: string | null}};
export type ResearchCell = {key: string; variant_index: number; name: string; model_kind: ResearchKind; seed: number; status: string; error: string | null; test_error: string | null; run_id: string | null; evaluation_id: string | null; final_test_id: string | null; validation_metrics?: Record<string,number>; test_metrics?: Record<string,number> | null; runtime_seconds?: number; model_artifact_sha256?: string};
export type ResearchView = {job: ResearchJob; validation_result_status?: string; cells: ResearchCell[]; families: Array<{name: string; role: "VALIDATION"|"TEST"; count: number; planned: number; complete: boolean; mean: Record<string,number>; sd: Record<string,number|null>}>; active: boolean; interrupted: boolean};
export type ResearchGroup = {group: string; count: number; mae: number; mse: number; rmse: number};
export type ResearchDetail = {run: TrainingRun; validation: AnalysisEvaluation|null; test: FinalTestEvaluation|null; validation_groups: ResearchGroup[]; validation_equal_group_rmse: number|null; test_groups: ResearchGroup[]; test_equal_group_rmse: number|null; deep_inspection?: ResearchDeepInspection | null};
export type ResearchFNF = {membership_kind?: "gaussian" | "sigmoid"; sigmoid_diagnostics?: unknown; run_id: string; model_artifact_sha256: string; role: "VALIDATION"; row_count: number; rule_generation_mode: string; layers: Array<{name: string; role: string; variables: Array<{name: string; terms: string[]; kind: string; centers?: number[]; spreads?: number[]; widths?: number[]; slopes?: number[]; working_range?: number[]}>; covered: string[]; missing: string[]; rule_count: number; output_names: string[]; rules: Array<{index: number; name: string; antecedents: Array<{variable: string; term: string}>; gate_probability: number; consequent: Record<string,unknown>; mean_normalized_weight: number; mean_raw_weight: number; max_normalized_weight: number; dominant_count: number; low_activity: boolean}>}>; trained_config: Record<string,unknown>; scientific_note: string};
export type DeepLayer = Omit<ResearchFNF["layers"][number], "variables" | "rules"> & {stage_name: string; input_indices: number[]; selected_inputs: number[]; selected_outputs: number[]; variables: Array<ResearchFNF["layers"][number]["variables"][number] & {selected_memberships: number[]}>; rules: Array<ResearchFNF["layers"][number]["rules"][number] & {selected_raw_weight: number; selected_normalized_weight: number; selected_rule_output: number[]; selected_weighted_output: number[]}>};
export type ResearchDeepInspection = Omit<ResearchFNF, "layers"> & {schema: string; evaluation_id: string; preprocessing_artifact_sha256: string; source_row: number; row_identity: string; prediction: number; saved_prediction: number; target: number; decision_input_mode: DeepDecisionMode; raw_feature_names: string[]; z0: number[]; validation_row_count: number; activity_source_rows: number[]; layers: DeepLayer[]};
export type ResearchExplanation = {explanation: ExplanationContract; check: ExplanationCheck|null; check_error: string|null; source_row: number};
