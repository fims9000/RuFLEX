import { EChartsOption } from "echarts";
import { useEffect, useMemo, useRef, useState } from "react";
import { DatasetState, ExecutionBackendDescriptor, LeakageAuditReport, ModelCapabilityContract, ProductApiError, ProjectSummary, RunCapabilityNegotiation, SplitContract, StudyJob, StabilityGatePolicy, StudyStabilityAnalysis, TrainingRun, TrainingStudy, TransformPipelineContract, TreePathEvidence, studioApi } from "../../api";
import { ChartSurface } from "../../charts/ChartSurface";
import { WorkspaceSectionNav } from "../../components/WorkspaceSectionNav";
import { WorkbenchMark } from "../../components/WorkbenchMark";
import { Button, EmptyState, StatusBadge } from "../../components/StudioPrimitives";
import { StudioTheme } from "../../design/tokens";
import { ui, uiLanguage, windowsAlpha } from "../../design/language";
import { StabilityLab } from "./StabilityLab";
import { formatEvidenceNumber } from "./formatEvidenceNumber";
import { frozenOrdinalCodes } from "./frozenOrdinalCodes";
import { FlatRunInspector } from "./ResearchStudio";
import { trainingRunMatchesRecovery } from "./trainingRecovery";
import { NativeInitialization } from "./NativeInitialization";
import { useInitializedFit } from "./useInitializedFit";

const NATIVE_ONE_SHOT_ADAPTERS = new Set(["native_linear", "native_decision_tree", "native_random_forest", "native_gradient_boosting"]);
const MODEL_NAMES_RU: Record<string, string> = {
  flat_neuro_fuzzy: "Нейро-нечёткая модель ANFIS",
  linear: "Логистическая / линейная регрессия",
  decision_tree: "Дерево решений",
  random_forest: "Случайный лес",
  gradient_boosting: "Градиентный бустинг",
  mlp: "Многослойный перцептрон (MLP)",
};

function modelNameRu(kind: string, task: string | undefined): string {
  if (["linear", "linear_regression", "logistic_regression"].includes(kind)) return task === "regression" ? "Линейная регрессия" : "Логистическая регрессия";
  return MODEL_NAMES_RU[kind] ?? kind;
}

function hasMeasuredTrajectory(run: TrainingRun): boolean {
  if (!run.trajectory.length) return false;
  // Earlier one-shot native runs persisted two repeated proxy points with an
  // empty history. Keep the object intact, but do not display them as epochs.
  return !NATIVE_ONE_SHOT_ADAPTERS.has(run.adapter_key ?? "") || !Array.isArray(run.training_summary.history) || run.training_summary.history.length > 0;
}

function trajectoryOption(run: TrainingRun): EChartsOption {
  const maximumLoss = run.trajectory.reduce((largest, point) => Math.max(largest, point.train_loss, point.validation_loss ?? 0), 0);
  return {
    tooltip: { trigger: "axis" },
    legend: { type: "scroll", top: 4, data: [ui("train loss", "Ошибка обучения"), ui("validation loss", "Ошибка валидации")] },
    grid: { left: 60, right: 44, top: 45, bottom: 54 },
    xAxis: { type: "value", name: ui("epoch", "Эпоха"), minInterval: 1 },
    yAxis: { type: "value", name: ui("loss", "Ошибка"), min: 0, max: maximumLoss < 1e-12 ? 1e-12 : undefined },
    series: [
      {
        name: ui("train loss", "Ошибка обучения"),
        type: "line",
        showSymbol: true,
        symbolSize: 5,
        data: run.trajectory.map((point) => [point.epoch, point.train_loss]),
      },
      {
        name: ui("validation loss", "Ошибка валидации"),
        type: "line",
        showSymbol: true,
        symbolSize: 5,
        connectNulls: false,
        data: run.trajectory.filter((point) => point.validation_loss !== null).map((point) => [point.epoch, point.validation_loss]),
      },
    ],
  };
}

function studyDistributionOption(study: TrainingStudy): EChartsOption {
  const varyingSplit = study.randomness_protocol === "SPLIT_VARIABILITY";
  const values = study.seed_runs.map((run) => run.validation_metrics[study.selection_metric]).filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const minimum = values.reduce((smallest, value) => Math.min(smallest, value), 0);
  const maximum = values.reduce((largest, value) => Math.max(largest, value), 0);
  return {
    tooltip: { trigger: "axis" },
    grid: { left: 54, right: 18, top: 28, bottom: 46 },
    xAxis: { type: "category", name: varyingSplit ? ui("split seed", "Зерно разбиения") : ui("training seed", "Зерно обучения"), data: study.seed_runs.map((run) => String(varyingSplit ? run.split_seed ?? run.split.split_seed : run.training_seed ?? run.seed)) },
    yAxis: { type: "value", name: study.selection_metric, min: minimum < 0 ? Math.min(minimum, -1e-12) : 0, max: maximum > 0 ? Math.max(maximum, 1e-12) : minimum < 0 ? 0 : 1e-12 },
    series: [{ name: study.selection_metric, type: "bar", data: study.seed_runs.map((run) => run.validation_metrics[study.selection_metric] ?? null) }],
  };
}

function studyTrajectoryOption(study: TrainingStudy): EChartsOption {
  const measuredRuns = study.seed_runs.filter(hasMeasuredTrajectory);
  const maximumLoss = measuredRuns.reduce((largest, run) => run.trajectory.reduce((current, point) => Math.max(current, point.validation_loss ?? 0), largest), 0);
  const seedLabel = (run: TrainingRun) => study.randomness_protocol === "SPLIT_VARIABILITY"
    ? `${ui("split", "Разбиение")} ${run.split_seed ?? run.split.split_seed} · ${ui("train", "Обучение")} ${run.training_seed ?? run.seed}`
    : `${ui("train", "Обучение")} ${run.training_seed ?? run.seed}`;
  return {
    tooltip: { trigger: "axis" },
    legend: { type: "scroll", data: measuredRuns.map(seedLabel) },
    grid: { left: 54, right: 18, top: 44, bottom: 34 },
    xAxis: { type: "value", name: ui("epoch", "Эпоха"), minInterval: 1 },
    yAxis: { type: "value", name: ui("validation loss", "Ошибка валидации"), min: 0, max: maximumLoss < 1e-12 ? 1e-12 : undefined },
    series: measuredRuns.map((run) => ({
      name: seedLabel(run),
      type: "line",
      showSymbol: true,
      symbolSize: 5,
      connectNulls: false,
      data: run.trajectory
        .filter((point) => point.validation_loss !== null)
        .map((point) => [point.epoch, point.validation_loss]),
    })),
  };
}

function studyStatistics(study: TrainingStudy) {
  const values = study.seed_runs
    .map((run) => run.validation_metrics[study.selection_metric])
    .filter((value): value is number => typeof value === "number")
    .sort((left, right) => left - right);
  if (!values.length) return null;
  const mean = values.reduce((total, value) => total + value, 0) / values.length;
  const median = values.length % 2
    ? values[(values.length - 1) / 2]
    : (values[values.length / 2 - 1] + values[values.length / 2]) / 2;
  const variance = values.reduce((total, value) => total + (value - mean) ** 2, 0) / values.length;
  return { mean, median, std: Math.sqrt(variance), min: values[0], max: values[values.length - 1] };
}

function NumberField({ label, value, min, max, step = 1, disabled, onChange }: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  return <label className="field-label">{label}<input type="number" value={value} min={min} max={max} step={step} disabled={disabled} onChange={(event) => {
    const next = Number(event.target.value);
    if (Number.isFinite(next)) onChange(next);
  }} /></label>;
}

const MAX_SEED = 0xffffffff;

function parseSeed(value: string): number | null {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const seed = Number(trimmed);
  return Number.isSafeInteger(seed) && seed <= MAX_SEED ? seed : null;
}

function parseStudySeeds(value: string): { seeds: number[]; error: string | null } {
  const tokens = value.split(",").map((token) => token.trim());
  if (tokens.some((token) => parseSeed(token) === null)) {
    return { seeds: [], error: "Use comma-separated whole-number seeds from 0 to 4294967295; invalid entries are not ignored." };
  }
  const seeds = tokens.map((token) => parseSeed(token)!);
  if (new Set(seeds).size !== seeds.length) return { seeds: [], error: "Each Study seed must be distinct." };
  if (seeds.length < 3) return { seeds: [], error: "Enter at least three distinct seeds to start a multi-seed Study." };
  if (seeds.length > 32) return { seeds: [], error: "A multi-seed Study accepts at most 32 seeds." };
  return { seeds, error: null };
}

function supportsModelKindTask(entry: ModelCapabilityContract, kind: string, task: string): boolean {
  const declared = entry.model_kind_tasks;
  return entry.training_model_kinds.includes(kind) && entry.supported_tasks.includes(task)
    && (!declared || Object.keys(declared).length === 0 || Boolean(declared[kind]?.includes(task)));
}

function firstModelKindForTask(entry: ModelCapabilityContract, task: string): string | undefined {
  return entry.training_model_kinds.find((kind) => supportsModelKindTask(entry, kind, task));
}

type NumericConstraint = { minimum?: number; exclusiveMinimum?: number; maximum?: number; exclusiveMaximum?: number; nullable?: boolean };
const API_TRAINING_CONSTRAINTS: Record<string, NumericConstraint & { integer?: boolean }> = {
  max_epochs: { minimum: 1, maximum: 2000, integer: true },
  learning_rate: { exclusiveMinimum: 0, maximum: 1 },
  batch_size: { minimum: 1, maximum: 100000, integer: true },
  patience: { minimum: 1, maximum: 2000, nullable: true, integer: true },
  max_rules: { minimum: 1, maximum: 128, integer: true },
  n_estimators: { minimum: 1, maximum: 5000, nullable: true, integer: true },
  max_depth: { minimum: 1, maximum: 1000, nullable: true, integer: true },
  hidden_units: { minimum: 2, maximum: 512, integer: true },
};
const PARAMETER_LABELS: Record<string, string> = {
  max_epochs: "Epochs", learning_rate: "Learning rate", batch_size: "Batch size", patience: "Patience",
  max_rules: "Max rules / layer", n_estimators: "Trees / estimators", max_depth: "Maximum depth",
  hidden_units: "Hidden units",
};

function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value as Record<string, unknown>).sort(([left], [right]) => left.localeCompare(right)).map(([key, item]) => `${JSON.stringify(key)}:${canonicalJson(item)}`).join(",")}}`;
  return JSON.stringify(value) ?? "undefined";
}

function isDefinitiveValidationRejection(reason: unknown): reason is ProductApiError {
  return reason instanceof ProductApiError
    && reason.status === 422
    && reason.code === "VALIDATION_FAILED"
    && typeof reason.detail === "string";
}

function trainingErrorText(message: string): string {
  if (message.startsWith("Unsupported or unavailable model adapter")) return ui(message, "В старом запуске не удалось обучить модель. Точная причина тогда не была сохранена; исходное сообщение доступно в технических подробностях.");
  if (message.startsWith("TRAIN_REQUIRES_BOTH_BINARY_CLASSES:")) return ui(message, "В обучающей выборке остался только один класс. Для обучения нужны примеры обоих классов: 0 и 1. Загрузите больше данных или проверьте разбиение. Для знакомства доступен учебный набор из 80 строк.");
  if (message.startsWith("BINARY_TARGET_LABELS_INVALID:")) return ui(message, "Для бинарной классификации целевой столбец должен содержать 0 и 1. Приведите метки к этим значениям перед загрузкой.");
  return message;
}

function numericConstraint(value: unknown): NumericConstraint {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const record = value as Record<string, unknown>;
  const result: NumericConstraint = {};
  for (const key of ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"] as const) {
    if (typeof record[key] === "number" && Number.isFinite(record[key])) result[key] = record[key] as number;
  }
  if (typeof record.nullable === "boolean") result.nullable = record.nullable;
  return result;
}

function parameterBounds(name: string, declared: unknown): { min?: number; max?: number } {
  const constraints = [API_TRAINING_CONSTRAINTS[name], numericConstraint(declared)].filter((item): item is NumericConstraint => Boolean(item));
  const lower = constraints.flatMap((item) => [item.minimum, item.exclusiveMinimum]).filter((value): value is number => typeof value === "number");
  const upper = constraints.flatMap((item) => [item.maximum, item.exclusiveMaximum]).filter((value): value is number => typeof value === "number");
  return {
    min: lower.length ? Math.max(...lower) : undefined,
    max: upper.length ? Math.min(...upper) : undefined,
  };
}

function validateTrainingParameters(model: ModelCapabilityContract | null, values: Record<string, number | null>): string[] {
  if (!model) return [];
  const errors: string[] = [];
  for (const [name, declaredValue] of Object.entries(model.parameter_constraints)) {
    if (!(name in API_TRAINING_CONSTRAINTS) || !(name in values)) continue;
    const api = API_TRAINING_CONSTRAINTS[name];
    const declared = numericConstraint(declaredValue);
    const value = values[name];
    const label = PARAMETER_LABELS[name] ?? name;
    if (value === null) {
      if (!api.nullable || declared.nullable !== true) errors.push(`${label} cannot be empty for this model.`);
      continue;
    }
    if (!Number.isFinite(value) || (api.integer && !Number.isSafeInteger(value))) {
      errors.push(`${label} must be a finite${api.integer ? " whole-number" : ""} value.`);
      continue;
    }
    const constraints = [api, declared];
    const minimum = constraints.flatMap((item) => [item.minimum, item.exclusiveMinimum]).filter((bound): bound is number => typeof bound === "number");
    const maximum = constraints.flatMap((item) => [item.maximum, item.exclusiveMaximum]).filter((bound): bound is number => typeof bound === "number");
    if (constraints.some((item) => item.minimum !== undefined && value < item.minimum || item.exclusiveMinimum !== undefined && value <= item.exclusiveMinimum)) {
      const bound = Math.max(...minimum);
      errors.push(`${label} must be ${constraints.some((item) => item.exclusiveMinimum === bound) ? "greater than" : "at least"} ${bound}.`);
    }
    if (constraints.some((item) => item.maximum !== undefined && value > item.maximum || item.exclusiveMaximum !== undefined && value >= item.exclusiveMaximum)) {
      const bound = Math.min(...maximum);
      errors.push(`${label} must be ${constraints.some((item) => item.exclusiveMaximum === bound) ? "less than" : "at most"} ${bound}.`);
    }
  }
  return errors;
}

export function ExperimentWorkspace({ project, dataset, datasetHydrationStatus = "available", datasetHydrationError = null, onRetryDatasetHydration = () => undefined, run, study: restoredStudy, studyHydrationStatus = "available", studyHydrationError = null, onRetryStudyHydration = () => undefined, finalTestState = "closed", onRetryFinalTestState, theme, onRun, onStudy, onOpenData, onOpenAnalysis, onOpenExplanation, onStabilityAnalysisChange, onStabilityGatePolicyChange }: {
  project: ProjectSummary;
  dataset: DatasetState | null;
  datasetHydrationStatus?: "idle" | "loading" | "none" | "available" | "error";
  datasetHydrationError?: string | null;
  onRetryDatasetHydration?: () => void;
  run: TrainingRun | null;
  study: TrainingStudy | null;
  studyHydrationStatus?: "idle" | "loading" | "none" | "available" | "error";
  studyHydrationError?: string | null;
  onRetryStudyHydration?: () => void;
  finalTestState?: "closed" | "opened" | "loading" | "error";
  onRetryFinalTestState?: () => void;
  theme: StudioTheme;
  onRun: (run: TrainingRun) => void;
  onStudy: (study: TrainingStudy) => void;
  onOpenData?: () => void;
  onOpenAnalysis?: () => void;
  onOpenExplanation?: () => void;
  onStabilityAnalysisChange?: (analysis: StudyStabilityAnalysis | null) => void;
  onStabilityGatePolicyChange?: (policy: StabilityGatePolicy | null) => void;
}) {
  const [seedText, setSeedText] = useState("42");
  const canStartTraining = finalTestState === "closed";
  const seed = parseSeed(seedText);
  const [modelKind, setModelKind] = useState("flat_neuro_fuzzy");
  const [maxEpochs, setMaxEpochs] = useState(20);
  const [learningRate, setLearningRate] = useState(0.01);
  const [batchSize, setBatchSize] = useState(32);
  const [patience, setPatience] = useState(8);
  const [maxRules, setMaxRules] = useState(8);
  const [nEstimators, setNEstimators] = useState(25);
  const [maxDepth, setMaxDepth] = useState<number | null>(null);
  const [hiddenUnits, setHiddenUnits] = useState(32);
  const [seedList, setSeedList] = useState("42, 43, 44");
  const [studyMode, setStudyMode] = useState<"TRAINING_VARIABILITY" | "SPLIT_VARIABILITY" | "COMBINED_VARIABILITY">("TRAINING_VARIABILITY");
  const [splitSeedText, setSplitSeedText] = useState("42");
  const splitSeed = parseSeed(splitSeedText);
  const [splitFamily, setSplitFamily] = useState<SplitContract["family"]>("RANDOM");
  const [groupColumn, setGroupColumn] = useState("");
  const [rigorProfile, setRigorProfile] = useState<"EXPLORATORY" | "CONFIRMATORY" | "HIGH_ASSURANCE_LIKE">("CONFIRMATORY");
  const [membershipKind, setMembershipKind] = useState<"gaussian" | "sigmoid">("gaussian");
  const [normalization, setNormalization] = useState<"none" | "standard" | "minmax">("standard");
  const [splitContract, setSplitContract] = useState<SplitContract | null>(null);
  const [splitContractRecovery, setSplitContractRecovery] = useState<{ request: Parameters<typeof studioApi.createSplitContract>[1]; datasetFingerprint: string; datasetArtifactSha256: string; error: string; notFound: boolean } | null>(null);
  const [recoveringSplitContract, setRecoveringSplitContract] = useState(false);
  const [splitEvidenceStatus, setSplitEvidenceStatus] = useState<"loading" | "loaded" | "error">("loading");
  const [splitEvidenceError, setSplitEvidenceError] = useState<string | null>(null);
  const [splitEvidenceReload, setSplitEvidenceReload] = useState(0);
  const [study, setStudy] = useState<TrainingStudy | null>(restoredStudy);
  const [studyJob, setStudyJob] = useState<StudyJob | null>(null);
  const [studyJobsStatus, setStudyJobsStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [studyJobsError, setStudyJobsError] = useState<string | null>(null);
  const [studyJobsReload, setStudyJobsReload] = useState(0);
  const [studyJobPollError, setStudyJobPollError] = useState<string | null>(null);
  const [pendingStudyRequest, setPendingStudyRequest] = useState<Parameters<typeof studioApi.startStudyJob>[1] | null>(null);
  const pendingStudyRequestRef = useRef<Parameters<typeof studioApi.startStudyJob>[1] | null>(null);
  const [running, setRunning] = useState(false);
  const initializedFit = useInitializedFit(project.session_id, project.project_id, project.read_only, onRun);
  const initialFitActive = initializedFit.active;
  const singleTrainingInFlightRef = useRef(false);
  const studyStartInFlightRef = useRef(false);
  const studyResumeInFlightRef = useRef(false);
  const studyCancelInFlightRef = useRef(false);
  const [cancellingStudy, setCancellingStudy] = useState(false);
  const splitContractMutationInFlightRef = useRef(false);
  const [splitContractMutationInFlight, setSplitContractMutationInFlight] = useState(false);
  const [trainingRecovery, setTrainingRecovery] = useState<{ config: Parameters<typeof studioApi.runTraining>[1]; requestedAt: number; error: string; notFound: boolean } | null>(null);
  const [recoveringTraining, setRecoveringTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [treeSample, setTreeSample] = useState<Record<string, string>>({});
  const [treeEvidence, setTreeEvidence] = useState<TreePathEvidence | null>(null);
  const [treeEvidenceStatus, setTreeEvidenceStatus] = useState<"idle" | "loading" | "none" | "available" | "other_run" | "error">("idle");
  const [treeEvidenceError, setTreeEvidenceError] = useState<string | null>(null);
  const [treeEvidenceReload, setTreeEvidenceReload] = useState(0);
  const [treePathRecovery, setTreePathRecovery] = useState<{ runId: string; sample: Record<string, number>; error: string; notFound: boolean } | null>(null);
  const [treePathRecovering, setTreePathRecovering] = useState(false);
  const [transformPipeline, setTransformPipeline] = useState<TransformPipelineContract | null>(null);
  const [leakageAudit, setLeakageAudit] = useState<LeakageAuditReport | null>(null);
  const [runSplitContract, setRunSplitContract] = useState<SplitContract | null>(null);
  const [dataEvidenceState, setDataEvidenceState] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [dataEvidenceError, setDataEvidenceError] = useState<string | null>(null);
  const [dataEvidenceReload, setDataEvidenceReload] = useState(0);
  const [catalog, setCatalog] = useState<ModelCapabilityContract[]>([]);
  const [catalogStatus, setCatalogStatus] = useState<"loading" | "loaded" | "error">("loading");
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [catalogReload, setCatalogReload] = useState(0);
  const [executionBackends, setExecutionBackends] = useState<ExecutionBackendDescriptor[]>([]);
  const [executionBackendStatus, setExecutionBackendStatus] = useState<"loading" | "loaded" | "error">("loading");
  const [executionBackendError, setExecutionBackendError] = useState<string | null>(null);
  const [executionBackendReload, setExecutionBackendReload] = useState(0);
  const [executionBackendKey, setExecutionBackendKey] = useState("local_executor");
  const [runCapabilities, setRunCapabilities] = useState<RunCapabilityNegotiation | null>(null);
  const [runCapabilitiesStatus, setRunCapabilitiesStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [runCapabilitiesError, setRunCapabilitiesError] = useState<string | null>(null);
  const [runCapabilitiesReload, setRunCapabilitiesReload] = useState(0);
  const option = useMemo(() => run ? trajectoryOption(run) : null, [run]);
  const statistics = useMemo(() => study ? studyStatistics(study) : null, [study]);
  useEffect(() => {
    const mode = run?.normalization?.mode;
    if (mode === "none" || mode === "standard" || mode === "minmax") setNormalization(mode);
  }, [run?.run_id]);
  const studySeedValidation = useMemo(() => parseStudySeeds(seedList), [seedList]);
  const validationFraction = splitContract?.validation_fraction ?? 0.2;
  const testFraction = splitContract?.test_fraction ?? 0.2;
  const splitSelectionMatchesFrozenContract = useMemo(() => {
    if (splitSeed === null) return false;
    if (!splitContract) return splitFamily === "RANDOM";
    const identityFields = ["group_column", "time_column", "site_column", "device_column", "spatial_column", "regime_column"] as const;
    const selectedIdentityField = {
      RANDOM: null,
      GROUP: "group_column", TEMPORAL: "time_column", SITE_HOLDOUT: "site_column",
      DEVICE_HOLDOUT: "device_column", SPATIAL: "spatial_column", REGIME: "regime_column",
    }[splitFamily];
    return splitContract.dataset_fingerprint === dataset?.contract.dataset_fingerprint
      && splitContract.dataset_artifact_sha256 === dataset?.contract.source_artifact_sha256
      && splitContract.family === splitFamily
      && splitContract.split_seed === splitSeed
      && identityFields.every((field) => splitContract[field] === (field === selectedIdentityField ? groupColumn || null : null));
  }, [dataset?.contract.dataset_fingerprint, dataset?.contract.source_artifact_sha256, groupColumn, splitContract, splitFamily, splitSeed]);
  const splitContractAlreadyFrozen = Boolean(splitContract && splitSelectionMatchesFrozenContract);
  const studySplitReady = studyMode === "TRAINING_VARIABILITY"
    ? splitSelectionMatchesFrozenContract
    : splitFamily === "RANDOM" && (studyMode !== "SPLIT_VARIABILITY" || seed !== null);
  useEffect(() => {
    setStudy(restoredStudy);
  }, [restoredStudy?.study_id]);
  useEffect(() => {
    let active = true;
    setTreeEvidence(null);
    setTreeEvidenceError(null);
    if (!run || run.model_kind !== "decision_tree") { setTreeEvidenceStatus("idle"); return () => { active = false; }; }
    setTreeEvidenceStatus("loading");
    studioApi.getLatestTreePath(project.session_id).then((evidence) => {
      if (!active) return;
      if (evidence.run_id === run.run_id) {
        setTreeEvidence(evidence);
        setTreeEvidenceStatus("available");
      } else {
        setTreeEvidenceStatus("other_run");
      }
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setTreeEvidenceStatus("none");
        return;
      }
      setTreeEvidenceStatus("error");
      setTreeEvidenceError(reason instanceof Error ? reason.message : "Saved tree-path evidence could not be verified.");
    });
    return () => { active = false; };
  }, [project.session_id, run?.run_id, run?.model_kind, treeEvidenceReload]);
  useEffect(() => {
    let active = true;
    setTransformPipeline(null);
    setLeakageAudit(null);
    setRunSplitContract(null);
    setDataEvidenceError(null);
    if (!run) {
      setDataEvidenceState("idle");
      return () => { active = false; };
    }
    const pipelineId = run.transform_pipeline_id;
    const auditId = run.leakage_audit_id;
    const hasSplit = Boolean(run.split.split_contract_id);
    if (!pipelineId && !auditId && !hasSplit) {
      setDataEvidenceState("idle");
      return () => { active = false; };
    }
    if (!pipelineId || !auditId) {
      setDataEvidenceState("error");
      setDataEvidenceError("The saved run has incomplete data-governance references; the missing evidence is not treated as absent or valid.");
      return () => { active = false; };
    }
    setDataEvidenceState("loading");
    Promise.all([
      studioApi.getTransformPipeline(project.session_id, pipelineId),
      studioApi.getLeakageAudit(project.session_id, auditId),
      run.split.split_contract_id ? studioApi.getSplitContract(project.session_id, run.split.split_contract_id) : Promise.resolve(null),
    ]).then(([pipeline, audit, frozenSplit]) => {
      if (!active) return;
      if (pipeline.pipeline_id !== run.transform_pipeline_id || pipeline.preprocessing_artifact_sha256 !== run.preprocessing_artifact_sha256 || audit.audit_id !== run.leakage_audit_id || pipeline.dataset_fingerprint !== dataset?.contract.dataset_fingerprint || audit.dataset_fingerprint !== pipeline.dataset_fingerprint || pipeline.split_contract_id !== (frozenSplit?.split_id ?? null) || audit.split_contract_id !== (frozenSplit?.split_id ?? null) || audit.transform_pipeline_id !== pipeline.pipeline_id) throw new Error("Persisted data evidence identity does not match the selected run.");
      setTransformPipeline(pipeline);
      setLeakageAudit(audit);
      setRunSplitContract(frozenSplit);
      setDataEvidenceState("loaded");
    }).catch((reason: unknown) => {
      if (active) {
        setDataEvidenceState("error");
        setDataEvidenceError(reason instanceof Error ? reason.message : "Persisted data-governance evidence could not be reopened.");
      }
    });
    return () => { active = false; };
  }, [project.session_id, dataset?.contract.dataset_fingerprint, run?.run_id, run?.transform_pipeline_id, run?.leakage_audit_id, run?.split.split_contract_id, dataEvidenceReload]);
  useEffect(() => {
    let active = true;
    setSplitEvidenceStatus("loading");
    setSplitEvidenceError(null);
    studioApi.listSplitContracts(project.session_id).then((contracts) => {
      if (!active) return;
      const current = contracts.at(-1) ?? null;
      setSplitContract(current);
      if (current) { setSplitFamily(current.family); setGroupColumn(current.group_column ?? current.time_column ?? current.site_column ?? current.device_column ?? current.spatial_column ?? current.regime_column ?? ""); setSplitSeedText(String(current.split_seed)); }
      setSplitEvidenceStatus("loaded");
    }).catch((reason) => {
      if (!active) return;
      setSplitContract(null);
      setSplitEvidenceStatus("error");
      setSplitEvidenceError(reason instanceof Error ? reason.message : "Saved split provenance could not be verified.");
    });
    return () => { active = false; };
  }, [project.session_id, splitEvidenceReload]);
  useEffect(() => {
    let active = true;
    if (!run) { setRunCapabilities(null); setRunCapabilitiesStatus("idle"); setRunCapabilitiesError(null); return () => { active = false; }; }
    setRunCapabilities(null);
    setRunCapabilitiesStatus("loading");
    setRunCapabilitiesError(null);
    studioApi.getTrainingRunCapabilities(project.session_id, run.run_id).then((capabilities) => {
      if (!active) return;
      setRunCapabilities(capabilities);
      setRunCapabilitiesStatus("loaded");
    }).catch((reason: unknown) => {
      if (!active) return;
      setRunCapabilitiesStatus("error");
      setRunCapabilitiesError(reason instanceof Error ? reason.message : "Saved run capabilities could not be verified.");
    });
    return () => { active = false; };
  }, [project.session_id, run?.run_id, runCapabilitiesReload]);
  useEffect(() => {
    let active = true;
    setCatalogStatus("loading");
    setCatalogError(null);
    studioApi.getModels().then((models) => {
      if (!active) return;
      setCatalog(models);
      setCatalogStatus("loaded");
    }).catch((reason) => {
      if (!active) return;
      setCatalog([]);
      setCatalogError(reason instanceof Error ? reason.message : "Model capability catalog request failed.");
      setCatalogStatus("error");
    });
    return () => { active = false; };
  }, [catalogReload]);
  useEffect(() => {
    let active = true;
    setExecutionBackendStatus("loading");
    setExecutionBackendError(null);
    studioApi.getRuntimeBackends().then((backends) => {
      if (!active) return;
      setExecutionBackends(backends);
      if (!backends.some((backend) => backend.identity.key === executionBackendKey)) setExecutionBackendKey(backends[0]?.identity.key ?? "local_executor");
      setExecutionBackendStatus("loaded");
    }).catch((reason: unknown) => {
      if (!active) return;
      setExecutionBackends([]);
      setExecutionBackendError(reason instanceof Error ? reason.message : "Execution backend catalog could not be verified.");
      setExecutionBackendStatus("error");
    });
    return () => { active = false; };
  }, [executionBackendReload]);
  const datasetTask = dataset?.contract.task;
  const activeStudyJob = Boolean(studyJob && ["QUEUED", "RUNNING"].includes(studyJob.status));
  const studyJobStateResolved = studyJobsStatus === "loaded";
  const compatibleModels = useMemo(() => catalog.filter((entry) => entry.key !== "deep_fuzzy_feature_learning" && entry.available && entry.capabilities.fit && !!datasetTask && Boolean(firstModelKindForTask(entry, datasetTask))), [catalog, datasetTask]);
  const selectedModel = compatibleModels.find((entry) => !!datasetTask && supportsModelKindTask(entry, modelKind, datasetTask)) ?? null;
  const selectedAdapterKey = selectedModel?.provider === "ruflex.builtin" ? null : selectedModel?.key ?? null;
  const supportsParameter = (name: string) => Boolean(selectedModel?.parameter_constraints[name]);
  const trainingParameterValues: Record<string, number | null> = { max_epochs: maxEpochs, learning_rate: learningRate, batch_size: batchSize, patience, max_rules: maxRules, n_estimators: nEstimators, max_depth: maxDepth, hidden_units: hiddenUnits };
  const parameterErrors = useMemo(() => validateTrainingParameters(selectedModel, trainingParameterValues), [selectedModel, maxEpochs, learningRate, batchSize, patience, maxRules, nEstimators, maxDepth, hiddenUnits]);
  const canExactTreePath = runCapabilities?.decisions.some((decision) => decision.capability === "exact_tree_path" && decision.status === "AVAILABLE") ?? false;
  const treeOrdinalCodes = frozenOrdinalCodes(transformPipeline, run);
  const categoricalTreeColumns = (run?.feature_columns ?? []).filter((column) => dataset?.profile.columns.some((item) => item.name === column && item.semantic_type === "categorical"));
  const categoricalTreeReady = categoricalTreeColumns.every((column) => Boolean(treeOrdinalCodes[column]));
  const treeInputValue = (column: string) => treeSample[column] ?? String(Object.values(treeOrdinalCodes[column] ?? {})[0] ?? 0);
  const invalidTreeFeature = run?.model_kind === "decision_tree"
    ? (run.feature_columns ?? []).find((column) => {
      const input = treeInputValue(column);
      return input.trim() === "" || !Number.isFinite(Number(input))
        || (Boolean(treeOrdinalCodes[column]) && !Object.values(treeOrdinalCodes[column]).includes(Number(input)));
    })
    : undefined;
  useEffect(() => { setTreeSample({}); }, [run?.run_id]);
  useEffect(() => {
    const defaults = selectedModel?.defaults;
    if (!defaults) return;
    if (selectedModel?.adapter_key === "native_flat_neuro_fuzzy") setMembershipKind(run?.model_kind === "flat_neuro_fuzzy" && run.model_spec?.membership_kind === "sigmoid" ? "sigmoid" : "gaussian");
    if (typeof defaults.max_epochs === "number") setMaxEpochs(defaults.max_epochs);
    if (typeof defaults.learning_rate === "number") setLearningRate(defaults.learning_rate);
    if (typeof defaults.batch_size === "number") setBatchSize(defaults.batch_size);
    if (typeof defaults.patience === "number") setPatience(defaults.patience);
    if (typeof defaults.max_rules === "number") setMaxRules(defaults.max_rules);
    if (typeof defaults.n_estimators === "number") setNEstimators(defaults.n_estimators);
    if (typeof defaults.hidden_units === "number") setHiddenUnits(defaults.hidden_units);
    if ("max_depth" in defaults) setMaxDepth(typeof defaults.max_depth === "number" ? defaults.max_depth : null);
  }, [selectedModel?.key]);
  useEffect(() => {
    if (datasetTask && compatibleModels.length && !compatibleModels.some((entry) => supportsModelKindTask(entry, modelKind, datasetTask))) setModelKind(firstModelKindForTask(compatibleModels[0], datasetTask)!);
  }, [compatibleModels, datasetTask, modelKind]);
  useEffect(() => {
    if (run && datasetTask === run.task && dataset?.contract.dataset_fingerprint === run.dataset_fingerprint
      && compatibleModels.some((entry) => supportsModelKindTask(entry, run.model_kind, datasetTask))) {
      setModelKind(run.model_kind);
      if (run.model_kind === "flat_neuro_fuzzy") setMembershipKind(run.model_spec?.membership_kind === "sigmoid" ? "sigmoid" : "gaussian");
    }
  }, [run?.run_id, datasetTask, dataset?.contract.dataset_fingerprint, compatibleModels]);
  const trainingModelKind = modelKind;
  const membershipSelection = trainingModelKind === "flat_neuro_fuzzy" && selectedModel?.adapter_key === "native_flat_neuro_fuzzy" && supportsParameter("membership_kind") ? {membership_kind: membershipKind} : {};
  useEffect(() => {
    let active = true;
    setStudyJobsStatus("loading");
    setStudyJobsError(null);
    studioApi.listStudyJobs(project.session_id).then((jobs) => {
      if (!active) return;
      const latest = [...jobs].reverse();
      const resumable = latest.find((job) => ["QUEUED", "RUNNING"].includes(job.status));
      const restoredStudyJob = restoredStudy
        ? latest.find((job) => job.study_id === restoredStudy.study_id)
        : undefined;
      setStudyJob(resumable ?? restoredStudyJob ?? latest[0] ?? null);
      setStudyJobsStatus("loaded");
    }).catch((reason) => {
      if (!active) return;
      setStudyJobsError(reason instanceof Error ? reason.message : "Saved Study jobs could not be restored.");
      setStudyJobsStatus("error");
    });
    return () => { active = false; };
  }, [project.session_id, restoredStudy?.study_id, studyJobsReload]);

  async function observeStudy(initial: StudyJob) {
    let job = initial;
    setStudyJobPollError(null);
    setStudyJob(job);
    while (["QUEUED", "RUNNING"].includes(job.status)) {
      await new Promise((resolve) => window.setTimeout(resolve, 250));
      try {
        job = await studioApi.getStudyJob(project.session_id, job.job_id);
      } catch (reason) {
        const message = reason instanceof Error ? reason.message : "Could not refresh the persisted Study job status.";
        setStudyJobPollError(message);
        return;
      }
      setStudyJob(job);
    }
    if (job.status !== "SUCCEEDED") throw new Error(job.error ?? `Study ${job.status.toLowerCase()}`);
    const result = await studioApi.getLatestTrainingStudy(project.session_id);
    setStudy(result); onStudy(result);
    setStudyJobsStatus("loaded");
    const selected = result.seed_runs.find((item) => item.run_id === result.selected_run_id);
    if (selected) onRun(selected);
  }

  async function train() {
    if (!canStartTraining) return;
    if (initializedFit.isBlocked() || singleTrainingInFlightRef.current || studyStartInFlightRef.current || splitContractMutationInFlightRef.current || running || splitContractRecovery || trainingRecovery) return;
    if (!studyJobStateResolved) {
      setError("Resolve saved Study job status before starting a single TrainingRun.");
      return;
    }
    if (activeStudyJob) {
      setError("A persisted StudyJob is still active. Resume or inspect that exact job before starting another fit.");
      return;
    }
    if (seed === null || splitSeed === null) {
      setError("Enter valid whole-number split and training seeds (0–4294967295) before fitting.");
      return;
    }
    if (!splitSelectionMatchesFrozenContract) {
      setError("Freeze a SplitContract matching the currently selected split family, identity column and seed before fitting.");
      return;
    }
    singleTrainingInFlightRef.current = true;
    setRunning(true);
    setError(null);
    const config: Parameters<typeof studioApi.runTraining>[1] = {
      model_kind: trainingModelKind, adapter_key: selectedAdapterKey, ...membershipSelection,
      seed, split_seed: splitContract?.split_seed ?? splitSeed, training_seed: seed, split_contract_id: splitContract?.split_id ?? null,
      rigor_profile: rigorProfile,
      normalization,
      max_epochs: maxEpochs,
      learning_rate: learningRate,
      batch_size: batchSize,
      patience,
      validation_fraction: validationFraction,
      test_fraction: testFraction,
      max_rules: maxRules,
      n_estimators: nEstimators,
      max_depth: maxDepth,
      hidden_units: hiddenUnits,
    };
    const requestedAt = Date.now();
    try {
      onRun(await studioApi.runTraining(project.session_id, config)); setTrainingRecovery(null);
    } catch (reason) {
      const definitiveValidationRejection = isDefinitiveValidationRejection(reason) || (reason instanceof ProductApiError && reason.status === 409 && reason.code === "PROJECT_BUSY");
      if (!definitiveValidationRejection) {
        setTrainingRecovery({ config, requestedAt, error: reason instanceof Error ? reason.message : "Training result response was uncertain.", notFound: false });
      }
      setError(trainingErrorText(reason instanceof Error ? reason.message : "Training failed"));
    } finally {
      singleTrainingInFlightRef.current = false;
      setRunning(false);
    }
  }
  async function recoverTrainingRun() {
    const pending = trainingRecovery;
    if (!pending) return;
    setRecoveringTraining(true); setError(null);
    try {
      const matches = (await studioApi.getTrainingRuns(project.session_id)).filter((candidate) => trainingRunMatchesRecovery(candidate, pending, dataset));
      if (matches.length === 1) {
        onRun(matches[0]); setTrainingRecovery(null); return;
      }
      if (matches.length > 1) {
        setTrainingRecovery({ ...pending, notFound: false, error: "Multiple runs match this request window and configuration. No run was selected; reopen run history and resolve the exact persisted identity." });
        return;
      }
      setTrainingRecovery({ ...pending, notFound: true, error: "No matching persisted TrainingRun is visible yet. Retry lookup later, or explicitly start a new fit with the frozen original settings." });
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Could not verify persisted TrainingRun history.";
      setTrainingRecovery({ ...pending, notFound: false, error: message }); setError(message);
    } finally { setRecoveringTraining(false); }
  }
  async function explicitlyRepeatTraining() {
    if (initializedFit.isBlocked()) return;
    if (!canStartTraining) return;
    const pending = trainingRecovery;
    if (!pending?.notFound || project.read_only || running || singleTrainingInFlightRef.current || studyStartInFlightRef.current || splitContractMutationInFlightRef.current || !studyJobStateResolved || activeStudyJob) return;
    singleTrainingInFlightRef.current = true;
    setRecoveringTraining(true); setRunning(true); setError(null);
    try { onRun(await studioApi.runTraining(project.session_id, pending.config)); setTrainingRecovery(null); }
    catch (reason) {
      const message = reason instanceof Error ? reason.message : "The explicitly repeated training request could not be confirmed.";
      setTrainingRecovery({ ...pending, notFound: false, error: message }); setError(message);
    } finally { singleTrainingInFlightRef.current = false; setRecoveringTraining(false); setRunning(false); }
  }
  async function freezeSplitContract() {
    if (splitContractRecovery || running || splitContractMutationInFlightRef.current || singleTrainingInFlightRef.current) return;
    if (splitContractAlreadyFrozen) return;
    if (!dataset) { setError("Confirm a DatasetContract before freezing split provenance."); return; }
    if (splitSeed === null) { setError("Enter a whole-number split seed from 0 to 4294967295 before freezing the split."); return; }
    splitContractMutationInFlightRef.current = true;
    setSplitContractMutationInFlight(true);
    setRunning(true); setError(null);
    try {
      if (splitFamily !== "RANDOM" && !groupColumn) throw new Error("Choose the declared identity column before freezing this split.");
      const identity = splitFamily === "GROUP" ? { group_column: groupColumn } : splitFamily === "TEMPORAL" ? { time_column: groupColumn } : splitFamily === "SITE_HOLDOUT" ? { site_column: groupColumn } : splitFamily === "DEVICE_HOLDOUT" ? { device_column: groupColumn } : splitFamily === "SPATIAL" ? { spatial_column: groupColumn } : splitFamily === "REGIME" ? { regime_column: groupColumn } : {};
      const request = { family: splitFamily, split_seed: splitSeed, validation_fraction: .2, test_fraction: .2, ...identity } as Parameters<typeof studioApi.createSplitContract>[1];
      try {
        const created = await studioApi.createSplitContract(project.session_id, request);
        setSplitContract(created); setSplitContractRecovery(null);
      } catch (reason) {
        const definitiveValidationRejection = isDefinitiveValidationRejection(reason);
        if (!definitiveValidationRejection) {
          setSplitContractRecovery({ request, datasetFingerprint: dataset.contract.dataset_fingerprint, datasetArtifactSha256: dataset.contract.source_artifact_sha256, error: reason instanceof Error ? reason.message : "SplitContract response was uncertain.", notFound: false });
        }
        throw reason;
      }
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not freeze split contract"); }
    finally { splitContractMutationInFlightRef.current = false; setSplitContractMutationInFlight(false); setRunning(false); }
  }
  function splitContractMatchesRecovery(candidate: SplitContract, pending: NonNullable<typeof splitContractRecovery>): boolean {
    const request = pending.request;
    return candidate.dataset_fingerprint === pending.datasetFingerprint
      && candidate.dataset_artifact_sha256 === pending.datasetArtifactSha256
      && candidate.family === request.family
      && candidate.split_seed === request.split_seed
      && candidate.validation_fraction === request.validation_fraction
      && candidate.test_fraction === request.test_fraction
      && candidate.group_column === (request.group_column ?? null)
      && candidate.time_column === (request.time_column ?? null)
      && candidate.site_column === (request.site_column ?? null)
      && candidate.device_column === (request.device_column ?? null)
      && candidate.spatial_column === (request.spatial_column ?? null)
      && candidate.regime_column === (request.regime_column ?? null);
  }
  async function recoverSplitContract() {
    const pending = splitContractRecovery;
    if (!pending) return;
    setRecoveringSplitContract(true); setError(null);
    try {
      const matches = (await studioApi.listSplitContracts(project.session_id)).filter((candidate) => splitContractMatchesRecovery(candidate, pending));
      const latest = matches.at(-1);
      if (!latest) {
        setSplitContractRecovery({ ...pending, notFound: true, error: "No matching saved SplitContract is visible yet. Retry lookup later, or explicitly repeat these exact split settings." });
        return;
      }
      setSplitContract(latest); setSplitContractRecovery(null);
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Could not recover the exact SplitContract.";
      setSplitContractRecovery({ ...pending, notFound: false, error: message }); setError(message);
    } finally { setRecoveringSplitContract(false); }
  }
  async function explicitlyRepeatSplitContract() {
    const pending = splitContractRecovery;
    if (!pending?.notFound || project.read_only || running || splitContractMutationInFlightRef.current || singleTrainingInFlightRef.current || dataset?.contract.dataset_fingerprint !== pending.datasetFingerprint || dataset.contract.source_artifact_sha256 !== pending.datasetArtifactSha256) return;
    splitContractMutationInFlightRef.current = true;
    setSplitContractMutationInFlight(true);
    setRecoveringSplitContract(true); setRunning(true); setError(null);
    try {
      setSplitContract(await studioApi.createSplitContract(project.session_id, pending.request)); setSplitContractRecovery(null);
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "The explicitly repeated SplitContract could not be confirmed.";
      setSplitContractRecovery({ ...pending, notFound: false, error: message }); setError(message);
    } finally { splitContractMutationInFlightRef.current = false; setSplitContractMutationInFlight(false); setRecoveringSplitContract(false); setRunning(false); }
  }
  async function trainStudy() {
    if (initializedFit.isBlocked()) return;
    if (!canStartTraining) return;
    if (studyStartInFlightRef.current || singleTrainingInFlightRef.current || splitContractMutationInFlightRef.current || running || splitContractRecovery || trainingRecovery) return;
    const pendingRequest = pendingStudyRequestRef.current;
    if (pendingRequest) {
      studyStartInFlightRef.current = true;
      setRunning(true);
      setError(null);
      try {
        const job = await studioApi.startStudyJob(project.session_id, pendingRequest);
        pendingStudyRequestRef.current = null;
        setPendingStudyRequest(null);
        await observeStudy(job);
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "The original Study request could not be recovered.");
      } finally {
        studyStartInFlightRef.current = false;
        setRunning(false);
      }
      return;
    }
    if (studyJob && ["QUEUED", "RUNNING"].includes(studyJob.status)) {
      setError("A persisted StudyJob is still active. Resume or inspect that exact job before starting another set of fits.");
      return;
    }
    if (splitContractRecovery) return;
    if (studyMode === "TRAINING_VARIABILITY" && splitSeed === null) {
      setError("Enter a whole-number fixed split seed from 0 to 4294967295 before starting this Study.");
      return;
    }
    if (studyMode === "SPLIT_VARIABILITY" && seed === null) {
      setError("Enter a whole-number fixed training seed from 0 to 4294967295 before starting this Study.");
      return;
    }
    if (!studySplitReady) {
      setError(studyMode === "TRAINING_VARIABILITY" ? "Freeze a SplitContract matching the selected split settings before starting this fixed-split Study." : "Split and combined variability Studies require RANDOM split family; their listed seeds define the varying splits.");
      return;
    }
    if (studySeedValidation.error) {
      setError(studySeedValidation.error);
      return;
    }
    if (studyHydrationStatus !== "none" && studyHydrationStatus !== "available") {
      setError("Resolve saved TrainingStudy status before starting another multi-seed Study.");
      return;
    }
    if (studyJobsStatus !== "loaded") {
      setError("Resolve saved Study job status before starting another multi-seed Study.");
      return;
    }
    const seeds = studySeedValidation.seeds;
    studyStartInFlightRef.current = true;
    setRunning(true);
    setError(null);
    try {
      const selectionMetric = dataset?.contract.task === "regression" ? "rmse" : "f1";
      const request: Parameters<typeof studioApi.startStudyJob>[1] = { client_request_id: crypto.randomUUID(), name: `${ui("Study", "Эксперимент")} ${new Date().toLocaleString(uiLanguage === "ru" ? "ru-RU" : undefined)}`, model_kind: trainingModelKind, adapter_key: selectedAdapterKey, ...membershipSelection, seeds, randomness_protocol: studyMode, split_seed: studyMode === "TRAINING_VARIABILITY" ? splitContract?.split_seed ?? splitSeed : null, training_seed: studyMode === "SPLIT_VARIABILITY" ? seed : null, split_contract_id: studyMode === "TRAINING_VARIABILITY" ? splitContract?.split_id ?? null : null, execution_backend_key: executionBackendKey, selection_metric: selectionMetric, normalization, max_epochs: maxEpochs, learning_rate: learningRate, batch_size: batchSize, patience, validation_fraction: validationFraction, test_fraction: testFraction, max_rules: maxRules, n_estimators: nEstimators, max_depth: maxDepth, hidden_units: hiddenUnits };
      pendingStudyRequestRef.current = request;
      setPendingStudyRequest(request);
      let job = await studioApi.startStudyJob(project.session_id, request);
      pendingStudyRequestRef.current = null;
      setPendingStudyRequest(null);
      await observeStudy(job);
    } catch (reason) {
      const definitiveValidationRejection = isDefinitiveValidationRejection(reason);
      if (definitiveValidationRejection) {
        pendingStudyRequestRef.current = null;
        setPendingStudyRequest(null);
      }
      setError(reason instanceof Error ? reason.message : "Multi-seed study failed");
    } finally {
      studyStartInFlightRef.current = false;
      setRunning(false);
    }
  }
  async function traceTree() {
    if (!run || treePathRecovery) return;
    if (!categoricalTreeReady || invalidTreeFeature) {
      setError(!categoricalTreeReady ? "Resolve this run's frozen categorical encoding before tracing." : `Enter a finite value for tree feature ${invalidTreeFeature}.`);
      return;
    }
    const sample = Object.fromEntries(run.feature_columns.map((column) => [column, Number(treeInputValue(column))])) as Record<string, number>;
    if (Object.values(sample).some((value) => !Number.isFinite(value))) {
      setError("Enter a finite value for every tree feature.");
      return;
    }
    setRunning(true); setError(null);
    try {
      let evidence: TreePathEvidence;
      try { evidence = await studioApi.createTreePath(project.session_id, run.run_id, sample); }
      catch (reason) {
        setTreePathRecovery({ runId: run.run_id, sample, error: reason instanceof Error ? reason.message : "Tree-path trace response was uncertain.", notFound: false });
        throw reason;
      }
      setTreeEvidence(evidence);
      setTreeEvidenceStatus("available");
      setTreeEvidenceError(null);
      setTreePathRecovery(null);
    }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Tree path trace failed"); }
    finally { setRunning(false); }
  }
  async function recoverTreePath() {
    const pending = treePathRecovery;
    if (!pending) return;
    setTreePathRecovering(true); setError(null);
    try {
      const latest = await studioApi.getLatestTreePath(project.session_id);
      if (latest.run_id !== pending.runId || canonicalJson(latest.input_sample) !== canonicalJson(pending.sample)) {
        setTreePathRecovery({ ...pending, notFound: true, error: "The latest tree trace has different run/sample identity; no replacement was created." });
        return;
      }
      setTreeEvidence(latest); setTreeEvidenceStatus("available"); setTreeEvidenceError(null); setTreePathRecovery(null);
    } catch (reason) {
      if (reason instanceof ProductApiError && reason.status === 404) {
        setTreePathRecovery({ ...pending, notFound: true, error: "No matching tree trace is visible yet. Retry lookup later, or explicitly repeat this exact trace if the original did not finish." });
      } else {
        const message = reason instanceof Error ? reason.message : "Could not recover the exact tree trace.";
        setTreePathRecovery({ ...pending, notFound: false, error: message }); setError(message);
      }
    } finally { setTreePathRecovering(false); }
  }
  async function explicitlyRepeatTreePath() {
    const pending = treePathRecovery;
    if (!pending?.notFound || run?.run_id !== pending.runId) return;
    setRunning(true); setError(null);
    try {
      const evidence = await studioApi.createTreePath(project.session_id, pending.runId, pending.sample);
      setTreeEvidence(evidence); setTreeEvidenceStatus("available"); setTreeEvidenceError(null); setTreePathRecovery(null);
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "The explicitly repeated tree trace could not be confirmed.";
      setTreePathRecovery({ ...pending, notFound: false, error: message }); setError(message);
    } finally { setRunning(false); }
  }
  async function cancelStudy() {
    if (studyCancelInFlightRef.current || !studyJob || !["QUEUED", "RUNNING"].includes(studyJob.status) || studyJob.cancel_requested) return;
    studyCancelInFlightRef.current = true;
    setCancellingStudy(true);
    try { setStudyJob(await studioApi.cancelStudyJob(project.session_id, studyJob.job_id)); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not cancel Study"); }
    finally { studyCancelInFlightRef.current = false; setCancellingStudy(false); }
  }
  async function resumeStudy() {
    if (initializedFit.isBlocked()) return;
    if (!canStartTraining) return;
    if (studyResumeInFlightRef.current || !studyJob || !["QUEUED", "RUNNING"].includes(studyJob.status)) return;
    studyResumeInFlightRef.current = true;
    setRunning(true); setError(null);
    try { await observeStudy(await studioApi.resumeStudyJob(project.session_id, studyJob.job_id)); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not resume Study"); }
    finally { studyResumeInFlightRef.current = false; setRunning(false); }
  }

  async function retryStudyStatus() {
    if (!studyJob) return;
    setRunning(true);
    setError(null);
    setStudyJobPollError(null);
    try { await observeStudy(await studioApi.getStudyJob(project.session_id, studyJob.job_id)); }
    catch (reason) { setStudyJobPollError(reason instanceof Error ? reason.message : "Could not refresh the persisted Study job status."); }
    finally { setRunning(false); }
  }

  if (datasetHydrationStatus !== "available" || !dataset) return <section className="feature-workspace">
    {initializedFit.monitor}
    {datasetHydrationStatus === "loading" || datasetHydrationStatus === "idle" ? <div role="status">{datasetHydrationStatus === "loading" ? ui("Loading the persisted DatasetContract before enabling training…", "Загрузка сохранённых данных…") : ui("Dataset state has not been checked.", "Данные ещё не проверены.")}</div> : datasetHydrationStatus === "error" ? <div className="error" role="alert"><strong>{ui("Could not restore the persisted DatasetContract.", "Не удалось загрузить сохранённые данные.")}</strong><p>{datasetHydrationError ?? ui("No empty-dataset state is inferred from this failure. Training is paused.", "Обучение приостановлено.")}</p><Button view="outlined" onClick={onRetryDatasetHydration}>{ui("Retry dataset check", "Повторить проверку")}</Button>{run && <p>{ui(`Saved run ${run.run_id.slice(0, 12)} remains loaded; its validation metrics are retained while dataset-dependent actions are paused.`, `Запуск ${run.run_id.slice(0, 12)} сохранён, но действия с данными приостановлены.`)}</p>}</div> : <EmptyState title={ui("No confirmed dataset", "Нет подтверждённых данных")}>{ui("Confirm a DatasetContract in Data before training a model.", "Сначала сохраните набор в разделе «Данные».")}</EmptyState>}
  </section>;

  return <section className="feature-workspace training-workspace">
    <WorkspaceSectionNav items={[{ id: "mint-training-config", label: ui("Protocol", "Настройки запуска") }, { id: "mint-training-result", label: ui("Result", "Результат") }, { id: "mint-training-capabilities", label: ui("Model capabilities", "Возможности моделей") }, { id: "mint-training-stability", label: ui("Stability", "Стабильность") }]}/>
    <div className="feature-toolbar">
      <div><h2>{ui("Train a model revision", "Запуск")}</h2><p>{finalTestState === "opened" ? ui("The final test is open for this dataset. Inspect saved results; further fitting is disabled.", "Финальный тест для этого набора уже открыт. Доступен просмотр сохранённых результатов; новое обучение отключено.") : canStartTraining ? ui("Canonical train-only preprocessing · held-out test remains locked.", "Предобработка по TRAIN. Финальный тест закрыт.") : ui("Verifying final-test status before enabling training…", "Проверка статуса финального теста перед обучением…")}</p></div>
      <div className="training-state" data-testid="training-status" data-state={splitContractMutationInFlight ? "saving-split" : running ? "running" : error ? "failed" : run ? "completed" : "ready"} role="status"><StatusBadge tone={running ? "warning" : error ? "danger" : run ? "success" : "info"}>{splitContractMutationInFlight ? ui("Saving split contract", "Сохранение разбиения") : running ? ui("Training", "Обучение") : error ? ui("Operation failed", "Ошибка операции") : run ? ui("Completed run", "Запуск завершён") : ui("Ready", "Готово")}</StatusBadge></div>
    </div>
    {finalTestState === "error" && <div className="error" role="alert">{ui("Could not verify final-test status. Training is paused.", "Не удалось проверить статус финального теста. Обучение приостановлено.")}{onRetryFinalTestState && <Button view="outlined" onClick={onRetryFinalTestState}>{ui("Retry final-test status", "Повторить проверку статуса теста")}</Button>}</div>}

    {dataset.contract.task === "binary_classification" && dataset.profile.row_count < 4 && <div className="info-message" role="status" data-testid="training-small-dataset">
      <strong>{ui("This is a schema example, not enough training data.", "Это пример структуры таблицы — строк для обучения недостаточно.")}</strong>
      <p>{ui("The dataset has fewer than four rows. Binary TRAIN needs both classes, in addition to validation and held-out test rows. Load the 80-row practice table or import your own file in Data.", "Для обучения нужны оба класса, а также отдельные строки для проверки. В разделе «Данные» доступен учебный набор из 80 строк и загрузка своего файла.")}</p>
      {onOpenData && <Button view="outlined" onClick={onOpenData}>{ui("Open Data", "Перейти к данным")}</Button>}
    </div>}

    <div className="training-grid">
      <section className="training-config-panel" id="mint-training-config" tabIndex={-1}>
        <div className="choice-heading">{(trainingModelKind === "linear_regression" || trainingModelKind === "logistic_regression") ? <WorkbenchMark kind="linear"/> : trainingModelKind === "flat_neuro_fuzzy" ? <WorkbenchMark kind="anfis"/> : null}<h3>{ui("Protocol", "Настройки запуска")}</h3></div>
        {initializedFit.monitor}
        {studyHydrationStatus === "loading" && <p role="status">{ui("Checking for a saved TrainingStudy…", "Проверка сохранённого эксперимента…")}</p>}
        {studyHydrationStatus === "idle" && <p role="status">{ui("Saved TrainingStudy status has not been checked.", "Состояние эксперимента ещё не проверено.")}</p>}
        {studyHydrationStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not restore saved TrainingStudy.", "Не удалось открыть сохранённый эксперимент.")}</strong> {studyHydrationError ?? "No empty Study state is inferred from this failure."} <Button view="outlined" size="s" onClick={onRetryStudyHydration}>{ui("Retry Study check", "Повторить загрузку эксперимента")}</Button></div>}
        {studyJobsStatus === "loading" && <p role="status">{ui("Checking saved Study jobs…", "Проверка задач эксперимента…")}</p>}
        {studyJobsStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not restore saved Study jobs.", "Не удалось восстановить задачи эксперимента.")}</strong> {studyJobsError ?? "No empty job state is inferred from this failure."} <Button view="outlined" size="s" onClick={() => setStudyJobsReload((current) => current + 1)}>{ui("Retry Study jobs", "Повторить загрузку задач")}</Button></div>}
        <details className="training-details" data-testid="training-data-summary"><summary>{dataset.profile.row_count} {ui("rows", "строк")} · {dataset.contract.feature_columns.length} {ui("features", "признаков")} · {ui("target", "цель")}: {dataset.contract.target}</summary>
        <dl className="compact-definition">
          <dt>{ui("Target", "Цель")}</dt><dd>{dataset.contract.target}</dd>
          <dt>{ui("Task", "Задача")}</dt><dd>{dataset.contract.task === "regression" ? ui("regression", "регрессия") : dataset.contract.task === "binary_classification" ? ui("binary_classification", "бинарная классификация") : dataset.contract.task}</dd>
          <dt>{ui("Features", "Признаки")}</dt><dd>{dataset.contract.feature_columns.join(", ")}</dd>
          {(dataset.contract.excluded_columns?.length ?? 0) > 0 && <><dt>{ui("Excluded from model", "Исключено")}</dt><dd>{dataset.contract.excluded_columns.join(", ")}</dd></>}
          <dt>{ui("Split", "Разбиение")}</dt><dd>{Math.round((1 - validationFraction - testFraction) * 100)}% {ui("train", "обучение")} · {Math.round(validationFraction * 100)}% {ui("validation", "валидация")} · {Math.round(testFraction * 100)}% {ui("locked test", "закрытый тест")}</dd>
          <dt>{ui("Frozen split", "Разбиение сохранено")}</dt><dd>{splitContract ? `${splitContract.family} · ${splitContract.split_id.slice(0, 8)}` : ui("No SplitContract saved; the selected split settings are not frozen as a contract", "Отдельный контракт не сохранён. Использованные строки разбиения сохранятся в результате обучения.")}</dd>
          <dt>{ui("Preprocessing", "Подготовка")}</dt><dd>{ui("train-only median/mode fill + ordinal encoding + ", "Заполнение и кодирование только на TRAIN · ")}{normalization === "none" ? ui("no scaling", "без нормализации") : normalization === "minmax" ? ui("min–max scaling", "масштабирование min–max") : ui("standardization", "стандартизация")}</dd>
          {run && <><dt>{ui("Saved run scaling", "Нормализация запуска")}</dt><dd>{String(run.normalization?.mode ?? "unknown")}</dd></>}
        </dl></details>
        <label className="field-label">{ui("Model", "Модель")}<select aria-label={ui("Training model", "Модель для обучения")} value={modelKind} disabled={running || project.read_only || !compatibleModels.length} onChange={(event) => setModelKind(event.target.value)}>{compatibleModels.map((entry) => <option key={entry.key} value={firstModelKindForTask(entry, datasetTask!)}>{ui(entry.display_name, MODEL_NAMES_RU[entry.key] ? modelNameRu(entry.key, datasetTask) : entry.display_name)}</option>)}</select></label>
        {trainingRecovery && <div className="error" role="alert" data-testid="training-run-recovery"><strong>{ui("Training response is uncertain; no second fit was started.","Результат обучения не подтверждён. Повторный запуск не выполнен.")}</strong><p>{trainingRecovery.error}</p><Button view="outlined" disabled={recoveringTraining} onClick={recoverTrainingRun}>{ui("Retry exact TrainingRun lookup","Найти сохранённый результат")}</Button>{trainingRecovery.notFound && <Button view="outlined" disabled={!canStartTraining || initialFitActive || recoveringTraining || running || project.read_only || !studyJobStateResolved || activeStudyJob} onClick={explicitlyRepeatTraining}>{ui("Explicitly start a new fit with these settings","Запустить новое обучение с этими параметрами")}</Button>}</div>}
        <Button view="action" disabled={!canStartTraining || initialFitActive || running || !!trainingRecovery || !!splitContractRecovery || !studyJobStateResolved || activeStudyJob || seed === null || splitSeed === null || !splitSelectionMatchesFrozenContract || project.read_only || splitEvidenceStatus !== "loaded" || catalogStatus !== "loaded" || !selectedModel || parameterErrors.length > 0} onClick={train} data-ruflex-action="training.run">{running ? ui("Training…", "Обучение…") : ui("Run real training", "Обучить модель")}</Button>
        {trainingModelKind === "flat_neuro_fuzzy" && membershipKind === "gaussian" && selectedModel?.provider === "ruflex.builtin" &&
          dataset.contract.task === "regression" && splitContract && splitSelectionMatchesFrozenContract && seed !== null &&
          <NativeInitialization
            key={JSON.stringify([project.session_id,dataset.contract.dataset_fingerprint,splitContract.split_id,seed,normalization,maxRules])}
            storage={`ruflex:init:${project.project_id}:${dataset.contract.dataset_fingerprint}:${splitContract.split_id}:${seed}:${normalization}:${maxRules}`}
            session={project.session_id} readOnly={project.read_only}
            settings={{split_contract_id:splitContract.split_id,split_seed:splitContract.split_seed,training_seed:seed,normalization,max_rules:maxRules}}
            fitSettings={{max_epochs:maxEpochs,learning_rate:learningRate,batch_size:batchSize,patience,rigor_profile:rigorProfile}}
            canFit={canStartTraining && !running && !trainingRecovery && !splitContractRecovery &&
              studyJobStateResolved && !activeStudyJob && !parameterErrors.length} start={initializedFit.start} active={initialFitActive} />}
        {running && <progress aria-label={ui("Training in progress", "Выполняется обучение")} data-testid="training-progress" />}
        {parameterErrors.length > 0 && <div className="error" role="alert">{ui("Review model settings before training: ", "Проверьте параметры модели: ")}{parameterErrors.join(" ")}</div>}
        {catalogStatus === "loading" && <p role="status">{ui("Checking available model adapters for this task…", "Проверка доступных моделей…")}</p>}
        {catalogStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not check available models.", "Не удалось проверить доступные модели.")}</strong> {catalogError} <Button view="outlined" size="s" onClick={() => setCatalogReload((current) => current + 1)} data-ruflex-action="training.catalog.retry">{ui("Retry model check", "Повторить проверку моделей")}</Button></div>}
        {catalogStatus === "loaded" && compatibleModels.length === 0 && <div className="info-message" role="status"><strong>{ui("No compatible model is available.", "Нет совместимой модели.")}</strong>{ui(" The catalog loaded, but no available adapter declares fit support for ", " В каталоге нет модели для задачи ")}{datasetTask}{ui(". Training remains disabled; install/register a compatible adapter or choose a dataset for a supported task.", ". Обучение заблокировано; выберите поддерживаемую задачу или совместимый адаптер.")}</div>}
        <details className="training-details" data-testid="training-settings"><summary>{ui("Training, split and experiment settings", "Дополнительные настройки")}</summary>
        {studyHydrationStatus === "none" && <p className="property-description" role="status">{ui("No saved TrainingStudy exists for this project yet; completed individual runs remain available.", "Эксперимент с несколькими запусками пока не сохранён.")}</p>}
        <div className="training-config-grid">
          <label className="field-label">{ui("Scaling", "Нормализация")}<select aria-label={ui("Training normalization", "Нормализация обучения")} value={normalization} disabled={running || project.read_only || activeStudyJob} onChange={(event) => setNormalization(event.target.value as "none" | "standard" | "minmax")}><option value="standard">{ui("Standard (TRAIN only)", "Стандартная (только TRAIN)")}</option><option value="minmax">{ui("Min–max (TRAIN only)", "Min–max (только TRAIN)")}</option><option value="none">{ui("None", "Без нормализации")}</option></select></label>
          <label className="field-label">{ui("Single-run training seed", "Случайное зерно обучения")}<input type="text" inputMode="numeric" value={seedText} aria-invalid={seed === null} aria-describedby="seed-input-help" disabled={running || project.read_only} onChange={(event) => setSeedText(event.target.value)} /></label>
          <label className="field-label">{ui("Split seed", "Случайное зерно разбиения")}<input type="text" inputMode="numeric" value={splitSeedText} aria-invalid={splitSeed === null} aria-describedby="seed-input-help" disabled={running || project.read_only} onChange={(event) => setSplitSeedText(event.target.value)} /></label>
          <label className="field-label">{ui("Split family", "Тип разбиения")}<select aria-label={ui("Split family", "Тип разбиения")} value={splitFamily} disabled={running || project.read_only} onChange={(event) => setSplitFamily(event.target.value as SplitContract["family"])}><option value="RANDOM">{ui("Random holdout", "Случайное")}</option><option value="GROUP">{ui("Group holdout", "По группам")}</option><option value="TEMPORAL">{ui("Temporal holdout", "По времени")}</option><option value="SITE_HOLDOUT">{ui("Site holdout", "По площадке")}</option><option value="DEVICE_HOLDOUT">{ui("Device holdout", "По устройству")}</option><option value="SPATIAL">{ui("Spatial-block holdout", "По пространственным блокам")}</option><option value="REGIME">{ui("Regime holdout", "По режиму")}</option></select></label>
          {splitFamily !== "RANDOM" && <label className="field-label">{splitFamily === "TEMPORAL" ? ui("Time", "Время") : ui("Declared identity", "Идентификатор группы")}<select aria-label={ui("Split identity column", "Столбец для разбиения")} value={groupColumn} disabled={running || project.read_only} onChange={(event) => setGroupColumn(event.target.value)}><option value="">{ui("Choose column", "Выберите столбец")}</option>{dataset.profile.columns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
          <label className="field-label">{ui("Rigor profile", "Профиль строгости")}<select aria-label={ui("Rigor profile", "Профиль строгости")} value={rigorProfile} disabled={running || project.read_only} onChange={(event) => setRigorProfile(event.target.value as typeof rigorProfile)}><option value="EXPLORATORY">{ui("Exploratory", "Исследовательский")}</option><option value="CONFIRMATORY">{ui("Confirmatory", "Подтверждающий")}</option><option value="HIGH_ASSURANCE_LIKE">{ui("High-assurance-like", "Повышенная строгость")}</option></select></label>
          {"membership_kind" in membershipSelection && <label className="field-label">{ui("Membership function", "Функция принадлежности")}<select data-testid="training-membership-kind" value={membershipKind} disabled={running || project.read_only || activeStudyJob} onChange={event=>setMembershipKind(event.target.value as "gaussian"|"sigmoid")}><option value="gaussian">{ui("Gaussian", "Гауссова")}</option><option value="sigmoid">{ui("Sigmoid", "Сигмоидальная")}</option></select></label>}
          {supportsParameter("max_epochs") && <NumberField label={ui("Epochs", "Эпохи")} value={maxEpochs} {...parameterBounds("max_epochs", selectedModel?.parameter_constraints.max_epochs)} step={1} disabled={running || project.read_only} onChange={setMaxEpochs} />}
          {supportsParameter("learning_rate") && <NumberField label={ui("Learning rate", "Скорость обучения")} value={learningRate} {...parameterBounds("learning_rate", selectedModel?.parameter_constraints.learning_rate)} step={0.001} disabled={running || project.read_only} onChange={setLearningRate} />}
          {supportsParameter("batch_size") && <NumberField label={ui("Batch size", "Размер пакета")} value={batchSize} {...parameterBounds("batch_size", selectedModel?.parameter_constraints.batch_size)} step={1} disabled={running || project.read_only} onChange={setBatchSize} />}
          {supportsParameter("patience") && <NumberField label={ui("Patience", "Ожидание улучшения")} value={patience} {...parameterBounds("patience", selectedModel?.parameter_constraints.patience)} step={1} disabled={running || project.read_only} onChange={setPatience} />}
          {supportsParameter("max_rules") && <NumberField label={ui("Max rules / layer", "Правил на слой")} value={maxRules} {...parameterBounds("max_rules", selectedModel?.parameter_constraints.max_rules)} step={1} disabled={running || project.read_only} onChange={setMaxRules} />}
          {supportsParameter("n_estimators") && <NumberField label={ui("Trees / estimators", "Число деревьев")} value={nEstimators} {...parameterBounds("n_estimators", selectedModel?.parameter_constraints.n_estimators)} step={1} disabled={running || project.read_only} onChange={setNEstimators} />}
          {supportsParameter("max_depth") && <label className="field-label">{ui("Maximum depth", "Максимальная глубина")}<input aria-label={ui("Maximum depth", "Максимальная глубина")} type="number" min={parameterBounds("max_depth", selectedModel?.parameter_constraints.max_depth).min} max={parameterBounds("max_depth", selectedModel?.parameter_constraints.max_depth).max} value={maxDepth ?? ""} placeholder={ui("unlimited", "без ограничения")} disabled={running || project.read_only} onChange={(event) => setMaxDepth(event.target.value === "" ? null : Number(event.target.value))} /></label>}
          {supportsParameter("hidden_units") && <NumberField label={ui("Hidden units", "Нейронов в скрытом слое")} value={hiddenUnits} {...parameterBounds("hidden_units", selectedModel?.parameter_constraints.hidden_units)} step={1} disabled={running || project.read_only} onChange={setHiddenUnits} />}
          <label className="field-label">{ui("Study seeds", "Случайные зёрна эксперимента")}<input aria-label={ui("Study seeds", "Seed эксперимента")} aria-invalid={Boolean(studySeedValidation.error)} aria-describedby="study-seeds-help" value={seedList} disabled={running || project.read_only} onChange={(event) => setSeedList(event.target.value)} /></label>
          <label className="field-label">{ui("Study randomness protocol", "Что меняется между запусками")}<select aria-label={ui("Study randomness protocol", "Что меняется между запусками")} value={studyMode} disabled={running || project.read_only} onChange={(event) => setStudyMode(event.target.value as typeof studyMode)}><option value="TRAINING_VARIABILITY">{ui("Training variability (fixed split)", "Обучение (разбиение фиксировано)")}</option><option value="SPLIT_VARIABILITY">{ui("Split variability (fixed training seed)", "Разбиение (seed обучения фиксирован)")}</option><option value="COMBINED_VARIABILITY">{ui("Combined variability", "Обучение и разбиение")}</option></select></label>
          <label className="field-label">{ui("Study execution backend", "Среда выполнения")}<select aria-label={ui("Study execution backend", "Среда выполнения")} value={executionBackendKey} disabled={running || project.read_only || executionBackendStatus !== "loaded" || !executionBackends.length} onChange={(event) => setExecutionBackendKey(event.target.value)}>{executionBackends.map((backend) => <option key={backend.identity.key} value={backend.identity.key}>{backend.identity.key} · {backend.identity.provider}</option>)}</select></label>
        </div>
        <p id="seed-input-help" className={seed === null || splitSeed === null ? "error" : "property-description"} role={seed === null || splitSeed === null ? "alert" : undefined}>{ui("Both seed fields require whole numbers from 0 to 4294967295. Blank, fractional and negative values are not submitted.", "Оба seed — целые числа от 0 до 4294967295.")}</p>
        {executionBackendStatus === "loading" && <p role="status">{ui("Checking available Study execution backends…", "Проверка среды эксперимента…")}</p>}
        {executionBackendStatus === "error" && <div className="error" role="alert" data-testid="execution-backend-catalog-error"><strong>{ui("Could not verify Study execution backends.", "Не удалось проверить среды эксперимента.")}</strong> {executionBackendError} <Button view="outlined" size="s" onClick={() => setExecutionBackendReload((current) => current + 1)}>{ui("Retry backend check", "Повторить проверку среды")}</Button></div>}
        {executionBackendStatus === "loaded" && executionBackends.length === 0 && <p role="status">{ui("No Study execution backend is currently available.", "Нет доступной среды выполнения эксперимента.")}</p>}
        {splitContractRecovery && <div className="error" role="alert" data-testid="split-contract-recovery"><strong>{ui("SplitContract save is uncertain; training is paused.", "Сохранение разбиения не подтверждено. Обучение приостановлено.")}</strong><p>{splitContractRecovery.error}</p><Button view="outlined" disabled={recoveringSplitContract} onClick={recoverSplitContract}>{ui("Retry exact SplitContract lookup", "Найти сохранённое разбиение")}</Button>{splitContractRecovery.notFound && <Button view="outlined" disabled={recoveringSplitContract || running || project.read_only} onClick={explicitlyRepeatSplitContract}>{ui("Explicitly repeat these exact split settings", "Повторить сохранение этого разбиения")}</Button>}</div>}
        {!splitSelectionMatchesFrozenContract && !splitContractRecovery && <p className="error" role="status">{ui("The selected split settings do not match a frozen SplitContract. Single-run training and fixed-split Studies require a matching contract; varying-split Studies use their declared RANDOM seeds instead.", "Настройки не совпадают с сохранённым разбиением. Обычное обучение и серии с фиксированным разбиением требуют совпадения; серии с разными разбиениями используют заданные зерна RANDOM.")}</p>}
        {studyMode !== "TRAINING_VARIABILITY" && <p className="info-message" role="status">{ui("This Study varies RANDOM split membership. Its runs do not reuse the project's active SplitContract; that frozen contract remains available for single runs and fixed-split Studies. Case-level Stability agreement is not claimed for unmatched validation rows.", "В этой серии меняется случайное разбиение. Сохранённое разбиение остаётся для обычного обучения и фиксированных серий. Согласие по отдельным строкам проверяется только на совпадающих примерах.")}</p>}
        {studyMode !== "TRAINING_VARIABILITY" && splitFamily !== "RANDOM" && <p className="error" role="status">{ui("Choose RANDOM split family for this Study protocol; declared group, temporal and holdout contracts cannot be silently applied to varying random splits.", "Для этой серии выберите случайное разбиение. Групповое, временное и фиксированное разбиения нельзя использовать вместо него.")}</p>}
        <Button view="outlined" disabled={running || !!splitContractRecovery || project.read_only || splitEvidenceStatus !== "loaded" || splitContractAlreadyFrozen || splitSeed === null} onClick={freezeSplitContract} data-ruflex-action="split.freeze">{splitContractMutationInFlight ? ui("Freezing split…", "Сохранение разбиения…") : splitContractAlreadyFrozen ? ui("SplitContract frozen", "Разбиение сохранено") : ui(`Freeze ${splitFamily} SplitContract`, "Сохранить разбиение")}</Button>
        <section className="info-message" aria-label={ui("Training choices", "Варианты обучения")}>
          <strong>{ui("Choose how to start", "Выберите запуск")}</strong>
          {uiLanguage === "en" ? <><p><strong>Run real training</strong> creates one fitted TrainingRun. Its training seed controls model fitting; the split seed controls row membership, even before an explicit SplitContract is saved.</p><p><strong>Run multi-seed study</strong> executes the distinct seeds listed above under the selected randomness protocol and preserves the per-seed results as a TrainingStudy. It requires at least three seeds.</p><p>For a fixed-split Study, listed seeds control fitting and the Split seed field is fixed. For split variability, listed seeds control row membership and the Single-run training seed field supplies the fixed training seed. Combined variability uses each listed seed for both.</p><p>Both paths use the declared training/validation workflow; opening this screen or changing settings does not start computation or unlock the test split.</p></> : <p>Один запуск или серия от трёх зерен. Зерно обучения меняет модель, зерно разбиения — состав выборок. Финальный тест закрыт.</p>}
        </section>
        <p id="study-seeds-help" className={studySeedValidation.error ? "error" : "property-description"} role={studySeedValidation.error ? "alert" : undefined}>{studySeedValidation.error ?? ui("Enter 3–32 distinct whole-number seeds from 0 to 4294967295, separated by commas.", "Для эксперимента: от 3 до 32 разных seed через запятую.")}</p>
        <Button view="outlined" disabled={!canStartTraining || initialFitActive || running || project.read_only || (!pendingStudyRequest && (!!(studyJob && ["QUEUED", "RUNNING"].includes(studyJob.status)) || !!trainingRecovery || !!splitContractRecovery || !studySplitReady || splitEvidenceStatus !== "loaded" || catalogStatus !== "loaded" || !selectedModel || Boolean(studySeedValidation.error) || parameterErrors.length > 0 || (studyHydrationStatus !== "none" && studyHydrationStatus !== "available") || studyJobsStatus !== "loaded" || executionBackendStatus !== "loaded" || !executionBackends.some((backend) => backend.identity.key === executionBackendKey)))} onClick={trainStudy} data-ruflex-action="study.start">{running ? ui("Training…", "Обучение…") : pendingStudyRequest ? ui("Retry same Study request", "Повторить запрос эксперимента") : ui("Run multi-seed study", "Запустить эксперимент")}</Button>
        {pendingStudyRequest && !running && <p role="status">{ui("Study submission status is uncertain. Retry uses the same request ID and frozen configuration; it will recover the existing job or safely report a mismatch.", "Отправка эксперимента не подтверждена. Повторный запрос использует прежний ID и сохранённые настройки, чтобы найти задачу или сообщить о несовпадении.")}</p>}
        </details>
        {uiLanguage === "ru" && studyJob && <div className={studyJob.status === "FAILED" ? "error" : "info-message"} data-testid="study-job-summary">
          <strong>{studyJob.dataset_fingerprint && studyJob.dataset_fingerprint !== dataset.contract.dataset_fingerprint ? "Предыдущий эксперимент" : "Сохранённый эксперимент"}: {({ FAILED: "завершился ошибкой", CANCELLED: "отменён", SUCCEEDED: "завершён", RUNNING: "выполняется", QUEUED: "ожидает запуска" } as Record<string, string>)[studyJob.status] ?? studyJob.status}</strong>
          <p>Успешных запусков: {studyJob.seed_states.filter((s) => s.status === "SUCCEEDED").length} из {studyJob.seed_states.length}.</p>
          {studyJob.status === "FAILED" && <p>Это сохранённый результат прошлого запуска, а не новая ошибка. Модель для сравнения не выбрана.{dataset.profile.row_count <= 3 ? " В наборе всего три строки — загрузите учебные данные или свою таблицу с примерами обоих классов." : " Проверьте причины ниже перед новым запуском."}</p>}
          {onOpenData && studyJob.status === "FAILED" && <Button view="outlined" onClick={onOpenData}>Перейти к данным</Button>}
          {["QUEUED", "RUNNING"].includes(studyJob.status) && !studyJob.cancel_requested && <><Button view="outlined" disabled={running || initialFitActive} onClick={resumeStudy} data-ruflex-action="study.resume">Продолжить эксперимент</Button><Button view="outlined" disabled={cancellingStudy} onClick={cancelStudy} data-ruflex-action="study.cancel">Остановить</Button></>}
          {studyJobPollError && <p role="alert">Не удалось обновить состояние. <Button view="outlined" onClick={retryStudyStatus}>Повторить</Button></p>}
          <details><summary>Технические подробности запуска</summary><p>{studyJob.error}</p>{studyJob.seed_states.map((state, i) => <p key={i}>Запуск {i + 1}: {state.status}{state.error && <> — {trainingErrorText(state.error)}<br /><code>{state.error}</code></>}</p>)}</details>
        </div>}
        {uiLanguage === "en" && <>
        {studyJob && <div className="info-message"><strong>{ui("Study job ", "Задача эксперимента ")}{studyJob.status}</strong> · {studyJob.execution_backend_key ?? studyJob.execution_backend} · {studyJob.seed_states.map((state) => `split ${state.split_seed ?? "unrecorded"} / train ${state.training_seed ?? state.seed}: ${state.status}`).join(" · ")} {(["QUEUED", "RUNNING"].includes(studyJob.status) && !studyJob.cancel_requested) && <><Button view="flat" size="s" disabled={running || initialFitActive} onClick={resumeStudy} data-ruflex-action="study.resume">{ui("Resume persisted study", "Продолжить сохранённый эксперимент")}</Button><Button view="flat" size="s" disabled={cancellingStudy} onClick={cancelStudy} data-ruflex-action="study.cancel">{cancellingStudy ? "Requesting cancellation…" : "Cancel study"}</Button></>} {studyJob.cancel_requested && ["QUEUED", "RUNNING"].includes(studyJob.status) && <small role="status">{ui("Cancellation requested. The active seed fit may finish; remaining seeds will not start, and this job cannot be resumed.", "Запрошена отмена. Текущее обучение может завершиться; остальные не начнутся. Продолжить эту задачу нельзя.")}</small>} {studyJob.recovery_note && <small>{studyJob.recovery_note}</small>}{studyJobPollError && <div className="error" role="alert"><strong>{ui("Study status could not be refreshed.", "Не удалось обновить состояние эксперимента.")}</strong> {studyJobPollError} <Button view="outlined" size="s" disabled={running} onClick={retryStudyStatus}>{ui("Retry Study status", "Повторить проверку состояния")}</Button></div>}</div>}
        {studyJob?.status === "CANCELLED" && <p className="property-description">{ui("This StudyJob is terminal and cannot be resumed. Seed fits completed before cancellation remain persisted; starting another Study creates new fits.", "Задача завершена и не возобновляется. Завершённые до отмены обучения сохранены. Новый эксперимент создаст новые обучения.")}</p>}
        {studyJob?.status === "FAILED" && <p className="property-description">{ui("This StudyJob is terminal and did not produce a selected TrainingStudy. Review the per-seed errors before starting another set of fits.", "Задача завершилась без выбранного результата. Проверьте ошибки отдельных запусков.")}</p>}
        {studyJob?.error && <p className="error" role="alert">{ui("StudyJob error: ", "Ошибка эксперимента: ")}{studyJob.error}</p>}
        {studyJob?.seed_states.map((state, index) => state.error ? <p className="error" role="alert" key={`${studyJob.job_id}-${index}`}>{ui("Split ", "Разбиение ")}{state.split_seed ?? "unrecorded"}{ui(" / train ", " / обучение ")}{state.training_seed ?? state.seed}: {trainingErrorText(state.error)}</p> : null)}
        </>}
        {splitEvidenceStatus === "loading" && <div role="status">{ui("Checking saved split provenance before enabling training…", "Проверка сохранённого разбиения…")}</div>}
        {splitEvidenceStatus === "error" && <div className="error" role="alert"><strong>{ui("Saved split provenance is unavailable.", "Сведения о разбиении недоступны.")}</strong>{ui(" Training is blocked rather than falling back to an unverified split. ", " Обучение заблокировано до проверки разбиения. ")}{splitEvidenceError} <Button view="outlined" size="s" onClick={() => setSplitEvidenceReload((current) => current + 1)}>{ui("Retry saved split check", "Повторить проверку разбиения")}</Button></div>}
        {project.read_only && <div className="info-message">{ui("Read-only projects cannot start training runs.", "В режиме чтения обучение недоступно.")}</div>}
      </section>

      <section className="training-result-panel" id="mint-training-result" tabIndex={-1}>
        {!run || !option ? <EmptyState title={ui("No training run yet", "Модель ещё не обучена")}>{ui("Start a run to produce a model artifact and validation evidence. Epoch-wise trajectories appear only when the estimator records them.", "После обучения здесь появятся метрики и графики.")}</EmptyState> : <>
          <h3 data-testid="trained-model-name" data-run-id={run.run_id}>{running || error ? ui("Previous result", "Предыдущий результат") : ui("Saved result", "Сохранённый результат")}: {ui(catalog.find((entry) => entry.training_model_kinds.includes(run.model_kind))?.display_name ?? run.model_kind, modelNameRu(run.model_kind, run.task ?? datasetTask))}</h3>
          {run.dataset_fingerprint !== dataset.contract.dataset_fingerprint ? <p className="info-message" role="status">{ui("This saved result belongs to a previous dataset. Train a model on the current dataset to continue.", "Этот результат относится к предыдущему набору данных. Обучите модель на текущем наборе, чтобы продолжить.")}</p> : run.model_kind !== trainingModelKind && <p className="info-message" role="status">{ui("This result belongs to the previously trained model. The model selected in the form has not been trained yet.", "Показан предыдущий результат. Модель, выбранная в настройках, ещё не обучена.")}</p>}
          {run.model_kind === "flat_neuro_fuzzy" && run.model_spec?.membership_kind === "sigmoid" && <FlatRunInspector key={`${project.session_id}:${run.run_id}`} sessionId={project.session_id} run={run} theme={theme}/>}
          <div className="training-metric-summary">{((run.task ?? dataset.contract.task) === "binary_classification" ? ["f1", "accuracy"] : ["rmse", "mae"]).map((name) => <div key={name}><span>{name.toUpperCase()} · {ui("validation", "валидация")}</span><strong>{typeof run.validation_metrics?.[name] === "number" ? formatEvidenceNumber(run.validation_metrics[name]!, 4) : "—"}</strong></div>)}</div>
          <div className="form-actions">{onOpenAnalysis && <Button view="action" disabled={run.dataset_fingerprint !== dataset.contract.dataset_fingerprint} onClick={onOpenAnalysis}>{ui("Open analysis", "Перейти к анализу")}</Button>}{onOpenExplanation && <Button view="outlined" disabled={run.dataset_fingerprint !== dataset.contract.dataset_fingerprint} onClick={onOpenExplanation}>{ui("Explain prediction", "Объяснить прогноз")}</Button>}</div>
          {run.model_kind === "decision_tree" && runCapabilitiesStatus === "loading" && <p role="status">{ui("Checking exact tree-path support for this persisted run…", "Проверка доступности пути дерева…")}</p>}
          {run.model_kind === "decision_tree" && runCapabilitiesStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not verify saved run capabilities.", "Не удалось проверить возможности сохранённой модели.")}</strong> {runCapabilitiesError}{ui(" Exact tree-path actions remain unavailable until this run is checked. ", " Путь дерева недоступен до проверки модели. ")}<Button view="outlined" size="s" onClick={() => setRunCapabilitiesReload((current) => current + 1)}>{ui("Retry run capability check", "Повторить проверку модели")}</Button></div>}
          {hasMeasuredTrajectory(run) && <div className="run-summary-strip">
            <div><span>{ui("Epoch 0", "Начальная ошибка")}</span><strong>{run.trajectory[0]?.validation_loss === null || run.trajectory[0]?.validation_loss === undefined ? "—" : formatEvidenceNumber(run.trajectory[0].validation_loss, 5)}</strong></div>
            <div><span>{ui("Best epoch", "Лучшая эпоха")}</span><strong>{run.training_summary.best_epoch ?? "—"}</strong></div>
            <div><span>{ui("Epochs ran", "Эпох выполнено")}</span><strong>{run.training_summary.epochs_ran ?? "—"}</strong></div>
            <div><span>{ui(`Best ${run.training_summary.monitor_name ?? "validation metric"}`, "Лучшая ошибка валидации")}</span><strong>{typeof run.training_summary.best_monitor_value === "number" ? formatEvidenceNumber(run.training_summary.best_monitor_value, 5) : "—"}</strong></div>
          </div>}
          {hasMeasuredTrajectory(run)
            ? <ChartSurface title={ui("Training trajectory · epoch 0 included", "Кривая обучения")} option={option} theme={theme} />
            : <p className="scientific-note">{ui("This estimator does not provide measured epoch-wise history; validation metrics remain available.", "Для этой модели история по эпохам не предусмотрена. Оценки качества показаны выше.")}</p>}
          <details className="run-provenance training-details"><summary>{ui("Saved model details", "Сведения о сохранённой модели")}</summary><div className="run-provenance-values">
            <StatusBadge tone="success">{ui("model artifact persisted", "Модель сохранена")}</StatusBadge>
            <code>{run.model_artifact_sha256.slice(0, 24)}…</code>
            {run.adapter_key && run.adapter_version && <><StatusBadge tone="info">{ui("runtime adapter", "Адаптер")}</StatusBadge><code data-testid="run-adapter-identity">{run.adapter_key}@{run.adapter_version}</code></>}
            {run.preprocessing_artifact_sha256 && <><StatusBadge tone="success">{ui("train-only preprocessing persisted", "Предобработка по обучающей выборке сохранена")}</StatusBadge><code>{run.preprocessing_artifact_sha256.slice(0, 24)}…</code></>}
            {run.transform_pipeline_id && <><StatusBadge tone="success">{ui("transform pipeline frozen", "Преобразования зафиксированы")}</StatusBadge><code>{run.transform_pipeline_id.slice(0, 12)}…</code></>}
            {run.leakage_audit_id && <><StatusBadge tone="success">{ui("leakage audit persisted", "Проверка утечки данных сохранена")}</StatusBadge><code>{run.leakage_audit_id.slice(0, 12)}…</code></>}
            <span>{ui("split seed ", "Зерно разбиения ")}{run.split_seed ?? run.split.split_seed}</span>
            <span>{ui("training seed ", "Зерно обучения ")}{run.training_seed ?? run.seed}</span>
            <span>{run.split.train_count}/{run.split.validation_count}/{run.split.test_count}{ui(" rows", " Строк")}</span>
          </div></details>
          {run.model_kind === "mlp" && <details className="data-governance-evidence" data-testid="mlp-run-summary">
            <summary>{ui("Saved MLP configuration", "Сохранённая конфигурация MLP")}</summary>
            <dl className="compact-definition">
              <dt>{ui("Architecture", "Архитектура")}</dt><dd>{Array.isArray(run.model_spec.layers) ? run.model_spec.layers.join(" → ") : "—"}</dd>
              <dt>{ui("Hidden units", "Нейронов в скрытом слое")}</dt><dd>{String(run.model_spec.hidden_units ?? "—")}</dd>
              <dt>{ui("Training settings", "Параметры обучения")}</dt><dd>{["max_epochs", "learning_rate", "batch_size", "patience"].map((key) => `${key}: ${String(run.declared_training_config?.parameters[key] ?? "—")}`).join(" · ")}</dd>
              <dt>{ui("Input features", "Входные признаки")}</dt><dd>{run.feature_columns.join(", ")}</dd>
            </dl>
            <p className="scientific-note">{ui("Occlusion and permutation SHAP describe this fitted model's predictions; they do not establish causal effects.", "Occlusion и permutation SHAP описывают предсказания обученной модели, но не доказывают причинное влияние признаков.")}</p>
          </details>}
          <details className="data-governance-evidence" data-testid="data-governance-evidence">
            <summary>{ui("Data governance evidence","Подробности подготовки данных")}</summary>
            {dataEvidenceState === "loading" && <p role="status">{ui("Loading persisted split, preprocessing and leakage-audit evidence…", "Загрузка сведений о разбиении, предобработке и утечке данных…")}</p>}
            {dataEvidenceState === "error" && <div className="error" role="alert"><strong>{ui("Could not verify this run’s data-governance evidence.", "Не удалось проверить сведения о данных запуска.")}</strong> {dataEvidenceError ?? "The saved run references are not treated as verified."} <Button view="outlined" size="s" onClick={() => setDataEvidenceReload((current) => current + 1)}>{ui("Retry data evidence", "Повторить проверку данных")}</Button></div>}
            {dataEvidenceState === "idle" && <p>{ui("No persisted transform or leakage-audit evidence is linked to this run.", "Для запуска не найдены сохранённые преобразования или проверка утечки.")}</p>}
            {dataEvidenceState === "loaded" && transformPipeline && leakageAudit && <>
              <dl className="compact-definition">
                <dt>{ui("Split contract", "Разбиение")}</dt><dd>{runSplitContract ? `${runSplitContract.family} · seed ${runSplitContract.split_seed}` : ui("No SplitContract linked; the run records its exact split seed and row identity", "Разбиение не связано с отдельной записью; запуск хранит точное начальное значение генератора и состав выборок")}</dd>
                {runSplitContract && <>
                  <dt>{ui("Exact source rows", "Строки исходных данных")}</dt><dd>{ui("Train ", "Обучение ")}{runSplitContract.role_source_rows.train.length}{ui(" · validation ", " · валидация ")}{runSplitContract.role_source_rows.validation.length}{ui(" · locked test ", " · закрытый тест ")}{runSplitContract.role_source_rows.test.length}</dd>
                  <dt>{ui("Split identity", "Идентификатор разбиения")}</dt><dd><code>{runSplitContract.split_identity}</code></dd>
                </>}
                <dt>{ui("Transform fit scope", "Область подгонки преобразований")}</dt><dd>{transformPipeline.fit_role}{ui(" only · ", " только · ")}{transformPipeline.steps.length}{ui(" persisted step(s)", " сохранённых шагов")}</dd>
                <dt>{ui("Feature order", "Порядок признаков")}</dt><dd>{transformPipeline.feature_order.join(", ") || "No features"}</dd>
                <dt>{ui("Preprocessing artifact", "Файл предобработки")}</dt><dd><code>{transformPipeline.preprocessing_artifact_sha256}</code></dd>
                <dt>{ui("Leakage audit", "Проверка утечки данных")}</dt><dd><StatusBadge tone={leakageAudit.status === "FAIL" ? "danger" : leakageAudit.status === "WARN" ? "warning" : "success"}>{leakageAudit.status}</StatusBadge> · {leakageAudit.rigor_profile} · {leakageAudit.findings.length}{ui(" finding(s)", " замечаний")}</dd>
              </dl>
              <ol className="data-governance-steps">{transformPipeline.steps.map((step, index) => <li key={`${step.step_type}-${index}`}><strong>{step.step_type}</strong>{ui(" · fit on ", " · подгонка на ")}{step.fit_role} · {step.input_columns.join(", ")} → {step.output_columns.join(", ")}</li>)}</ol>
              {leakageAudit.findings.length > 0 ? <ul className="data-governance-findings">{leakageAudit.findings.map((finding, index) => <li key={`${finding.code}-${index}`}><strong>{finding.severity.toUpperCase()} · {finding.code}</strong><span>{finding.remediation}</span></li>)}</ul> : <p>{ui("No structural leakage findings were recorded by this audit.", "Структурных признаков утечки не обнаружено.")}</p>}
              <p className="scientific-note">{leakageAudit.scientific_note}</p>
            </>}
          </details>
          {study && <>
            <ChartSurface title={`Validation ${study.selection_metric} across seeds`} option={studyDistributionOption(study)} theme={theme} />
            {study.seed_runs.some(hasMeasuredTrajectory)
              ? <ChartSurface title={ui("Validation-loss trajectories · epoch 0 included", "Кривые ошибки валидации с эпохи 0")} option={studyTrajectoryOption(study)} theme={theme} />
              : <p className="scientific-note">{ui("These estimators do not provide measured epoch-wise validation-loss history.", "Для этих моделей нет измерений ошибки по эпохам.")}</p>}
            {statistics && <div className="run-summary-strip"><div><span>{ui("Mean", "Среднее")}</span><strong>{formatEvidenceNumber(statistics.mean, 5)}</strong></div><div><span>{ui("Median", "Медиана")}</span><strong>{formatEvidenceNumber(statistics.median, 5)}</strong></div><div><span>{ui("Std", "Стандартное отклонение")}</span><strong>{formatEvidenceNumber(statistics.std, 5)}</strong></div><div><span>{ui("Min / max", "Минимум / максимум")}</span><strong>{formatEvidenceNumber(statistics.min, 5)} / {formatEvidenceNumber(statistics.max, 5)}</strong></div></div>}
            <div className="info-message">{study.selection_reason}</div>
          </>}
          {run.model_kind === "decision_tree" && runCapabilitiesStatus === "loaded" && canExactTreePath && <section className="tree-path-panel">
            <span className="eyebrow">{ui("EXACT TREE EXECUTION PATH", "ТОЧНЫЙ ПУТЬ В ДЕРЕВЕ")}</span>
            <p>{ui("Structural execution evidence from the persisted declarative tree; it is not a post-hoc attribution.", "Путь вычисляется по сохранённой структуре дерева, а не с помощью метода оценки вклада признаков после прогноза.")}</p>
            {treeEvidenceStatus === "loading" && <p role="status">{ui("Checking saved tree-path evidence for this run…", "Проверка сохранённого пути для этого запуска…")}</p>}
            {treeEvidenceStatus === "none" && <p>{ui("No saved tree-path evidence exists yet for this project.", "Сохранённого пути дерева для проекта ещё нет.")}</p>}
            {treeEvidenceStatus === "other_run" && <p>{ui("The latest saved tree path belongs to another run; it is not shown as evidence for this run.", "Последний сохранённый путь относится к другому запуску и не используется как результат текущего.")}</p>}
            {treeEvidenceStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not load saved tree-path evidence.", "Не удалось загрузить сохранённый путь дерева.")}</strong> {treeEvidenceError} <Button view="outlined" size="s" onClick={() => setTreeEvidenceReload((current) => current + 1)}>{ui("Retry tree-path check", "Повторить загрузку пути")}</Button></div>}
            <div className="training-config-grid">{run.feature_columns.map((column) => <label className="field-label" key={column}>{column}{treeOrdinalCodes[column]
              ? <select aria-label={ui(`Tree input ${column}`, `Вход дерева: ${column}`)} aria-invalid={invalidTreeFeature === column} value={treeInputValue(column)} onChange={(event) => setTreeSample((current) => ({ ...current, [column]: event.target.value }))}>{Object.entries(treeOrdinalCodes[column]).map(([category, code]) => <option key={category} value={code}>{category} {ui("· frozen code", "· зафиксированный код")} {code}</option>)}</select>
              : <input aria-label={ui(`Tree input ${column}`, `Вход дерева: ${column}`)} aria-invalid={invalidTreeFeature === column} type="number" value={treeInputValue(column)} onChange={(event) => setTreeSample((current) => ({ ...current, [column]: event.target.value }))} />}</label>)}</div>
            {!categoricalTreeReady && <p role="alert">{ui("Resolve this run's frozen categorical encoding in Data governance evidence before tracing a categorical sample.", "Перед трассировкой категориального примера восстановите зафиксированное кодирование категорий в разделе сведений о данных.")}</p>}
            {invalidTreeFeature && <p role="alert">{ui("Enter a finite value for tree feature", "Введите конечное число для признака")} {invalidTreeFeature}{ui("; a blank field is not zero.", "; пустое поле не равно нулю.")}</p>}
            {treePathRecovery && <div className="error" role="alert" data-testid="tree-path-recovery"><strong>{ui("Tree-path save is uncertain; no duplicate was submitted.", "Сохранение пути не подтверждено; повторный запрос не отправлен.")}</strong><p>{treePathRecovery.error}</p><Button view="outlined" disabled={treePathRecovering} onClick={recoverTreePath}>{ui("Retry exact tree-path lookup", "Повторить поиск пути")}</Button>{treePathRecovery.notFound && <Button view="outlined" disabled={treePathRecovering || running || project.read_only || run.run_id !== treePathRecovery.runId} onClick={explicitlyRepeatTreePath}>{ui("Explicitly repeat this exact trace", "Повторить трассировку")}</Button>}</div>}
            <Button view="outlined" disabled={running || !!treePathRecovery || project.read_only || !categoricalTreeReady || !!invalidTreeFeature} onClick={traceTree} data-ruflex-action="tree_path.trace">{ui("Trace exact tree path", "Проследить точный путь дерева")}</Button>
            {treeEvidence && <div className="info-message"><strong>{treeEvidence.label}</strong><br />{treeEvidence.steps.map((step) => ui(`Node ${step.node_id}: ${step.feature_name} ≤ ${step.threshold.toFixed(4)} → ${step.decision.toUpperCase()}`, `Узел ${step.node_id}: ${step.feature_name} ≤ ${step.threshold.toFixed(4)} → ${step.decision.toUpperCase()}`)).join(" · ")}<br />{ui("Leaf", "Лист")} {treeEvidence.leaf_id} {ui("→ prediction", "→ прогноз")} {treeEvidence.prediction.toFixed(5)}</div>}
          </section>}
          {run.model_kind === "random_forest" && <section className="tree-path-panel"><span className="eyebrow">{ui("ENSEMBLE STRUCTURAL EVIDENCE", "СТРУКТУРА АНСАМБЛЯ")}</span><h3>{String(run.model_spec.tree_count ?? "—")} {ui("persisted constituent trees", "сохранённых деревьев")}</h3><p>{ui("The final forest prediction is an aggregation of all trees. RuFLEX deliberately does not present one tree path as an exact explanation of the ensemble.", "Итоговый прогноз леса агрегирует результаты всех деревьев. Путь одного дерева не является точным объяснением ансамбля.")}</p><dl className="compact-definition"><dt>{ui("Total nodes", "Всего узлов")}</dt><dd>{String(run.model_spec.node_count ?? "—")}</dd><dt>{ui("Maximum depth", "Максимальная глубина")}</dt><dd>{String(run.model_spec.max_depth ?? "—")}</dd><dt>{ui("Leaves", "Листья")}</dt><dd>{String(run.model_spec.leaf_count ?? "—")}</dd><dt>{ui("Exact ensemble path", "Единый точный путь ансамбля")}</dt><dd>{ui("Not available", "Недоступен")}</dd></dl></section>}
          {run.model_kind === "gradient_boosting" && <section className="tree-path-panel"><span className="eyebrow">{ui("STAGEWISE ENSEMBLE STRUCTURAL EVIDENCE", "СТРУКТУРА ПОСЛЕДОВАТЕЛЬНОГО АНСАМБЛЯ")}</span><h3>{String(run.model_spec.tree_count ?? "—")} {ui("persisted boosting trees", "сохранённых деревьев бустинга")}</h3><p>{ui("The prediction is a weighted stagewise aggregation. A single constituent-tree path is not an exact explanation of this ensemble.", "Прогноз представляет собой взвешенную сумму результатов последовательных деревьев. Путь одного дерева не является точным объяснением ансамбля.")}</p><dl className="compact-definition"><dt>{ui("Total nodes", "Всего узлов")}</dt><dd>{String(run.model_spec.node_count ?? "—")}</dd><dt>{ui("Maximum depth", "Максимальная глубина")}</dt><dd>{String(run.model_spec.max_depth ?? "—")}</dd><dt>{ui("Leaves", "Листья")}</dt><dd>{String(run.model_spec.leaf_count ?? "—")}</dd><dt>{ui("Exact ensemble path", "Единый точный путь ансамбля")}</dt><dd>{ui("Not available", "Недоступен")}</dd></dl></section>}
        </>}
      </section>
    </div>
    <details className="training-details" id="mint-training-capabilities" tabIndex={-1} data-testid="model-capability-details"><summary>{ui("Model capabilities", "Возможности моделей")}</summary>{windowsAlpha && <p className="property-description">{ui("Windows qualification of additional model/task configurations is limited; inspect the adapter limitations below.", "Windows-квалификация дополнительных сочетаний модели и задачи ограничена; см. ограничения адаптеров ниже.")}</p>}<div className="data-table-wrap" tabIndex={0} role="region" aria-label={ui("Model adapter capabilities table", "Возможности моделей")}><table className="data-table"><thead><tr><th>{ui("model", "Модель")}</th><th>{ui("family", "Семейство")}</th><th>{ui("available", "Доступность")}</th><th>{ui("capabilities", "Возможности")}</th><th>{ui("evidence boundary", "Ограничения")}</th></tr></thead><tbody>{catalog.map((entry) => <tr key={entry.key}><td>{entry.display_name}</td><td>{entry.family}</td><td>{entry.available ? ui("available", "доступно") : entry.unavailability_reason ?? ui("not available", "недоступно")}</td><td>{Object.entries(entry.capabilities).filter(([, value]) => value).map(([key]) => key).join(", ") || "—"}</td><td>{entry.limitations.join(" ") || "—"}</td></tr>)}</tbody></table></div></details>
    <details className="training-details" id="mint-training-stability" tabIndex={-1} open={!!study}><summary>{ui("Cross-run stability", "Стабильность между запусками")}</summary><StabilityLab key={project.session_id} project={project} study={study} theme={theme} onAnalysisChange={onStabilityAnalysisChange} onPolicyChange={onStabilityGatePolicyChange} /></details>
    {error && <div className="error" role="alert">{error}</div>}
  </section>;
}
