import { ChangeEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { AppShell } from "../shell/AppShell";
import { WorkbenchMark } from "../components/WorkbenchMark";
import { RibbonArtwork } from "../components/RibbonArtwork";
import { WorkspaceSectionNav } from "../components/WorkspaceSectionNav";
import { ModelCatalog } from "../features/modelbuild/ModelCatalog";
import {
  Button,
  EmptyState,
  StatusBadge,
  TextInput,
} from "../components/StudioPrimitives";
import { ChartSurface } from "../charts/ChartSurface";
import { chartFixtures } from "../charts/fixtureOptions";
import { FlowGrammar } from "../flow/FlowGrammar";
import { ProjectLineage } from "../flow/ProjectLineage";
import { projectStudyNextStep } from "./projectOverview";
import {
  ArtifactRecord,
  ProductApiError,
  AnalysisEvaluation,
  AnalysisComparison,
  CalibrationTransform,
  DecisionThresholdPolicy,
  FinalTestEvaluation,
  ExplanationCheck,
  BehaviorSpec,
  BehaviorSpecResult,
  BehaviorRevisionComparison,
  SelectivePredictionPolicy,
  ExplanationReproducibilityAnalysis,
  ExhaustiveLabResult,
  AssuranceCase,
  VerificationBundle,
  ExplanationContract,
  ExpertCorrectionRevision,
  TreePathEvidence,
  DatasetConfirmation,
  DatasetProfile,
  DatasetState,
  FISEvaluation,
  FISSpec,
  GeneralizationResponse,
  LineageGraph,
  LineageNode,
  LeakageAuditReport,
  SplitContract,
  TransformPipelineContract,
  ProjectSummary,
  ProjectIntegrityReport,
  ScopeClassification,
  SliceAnalysis,
  TrainingRun,
  TrainingStudy,
  StudyStabilityAnalysis,
  StabilityGatePolicy,
  studioApi,
} from "../api";
import { StudioTheme } from "../design/tokens";
import { ui, uiLanguage, uiStatus } from "../design/language";
import { TrainDatasetStatistics } from "../features/data/TrainDatasetStatistics";
import { DatasetLibrary } from "../features/data/DatasetLibrary";
import { DatasetPreviewPlot } from "../features/data/DatasetPreviewPlot";
import { learningDatasetForHash } from "../features/data/learningDatasets";
import { BuildWorkspace } from "../features/modelbuild/BuildWorkspace";
import { EvidenceWorkspace } from "../features/evidence/EvidenceWorkspace";
import { ResearchStudio } from "../features/training/ResearchStudio";
import { ExperimentWorkspace } from "../features/training/ExperimentWorkspace";
import { EvaluationWorkspace } from "../features/training/EvaluationWorkspace";
import { ExternalPredictionWorkspace } from "../features/training/ExternalPredictionWorkspace";
import { ProjectExplorer } from "../explorer/ProjectExplorer";

type Panels = "explorer" | "inspector" | "bottom";
const WORKBENCH_TITLES_RU: Record<string, string> = { PROJECT: "Проект", DATA: "Данные", MODELS: "Модели", STUDIES: "Обучение", ANALYSES: "Анализ", EVIDENCE: "Доказательства", HISTORY: "История" };
const WORKBENCH_TITLES_EN: Record<string, string> = { PROJECT: "Project", DATA: "Data", MODELS: "Models", STUDIES: "Training", ANALYSES: "Analysis", EVIDENCE: "Evidence", HISTORY: "History" };
const WORKBENCH_DESCRIPTIONS: Record<string, [string, string]> = {
  DATA: ["Source, schema and confirmed roles", "Источник, схема и роли столбцов"],
  MODELS: ["Model catalog and FIS editor", "Каталог моделей и редактор FIS"],
  STUDIES: ["Training settings and saved runs", "Параметры обучения и сохранённые запуски"],
  ANALYSES: ["Validation, final test and external inference", "Валидация, финальный тест и внешний прогноз"],
  EVIDENCE: ["Exact traces, explanations and verification", "Трассы, объяснения и проверка результатов"],
  HISTORY: ["Saved objects and their relationships", "Сохранённые объекты и связи"],
};
const MAX_DATASET_UPLOAD_BYTES = 5_000_000;
const SYNTHETIC_PRACTICE_CSV = [
  "entity_id,temperature,torque,target",
  ...Array.from({ length: 80 }, (_, index) => {
    const temperature = 10 + index % 20;
    const torque = 20 + index * 7 % 30;
    return `practice-${String(index + 1).padStart(3, "0")},${temperature},${torque},${index % 20 >= 10 ? 1 : 0}`;
  }),
].join("\n") + "\n";
const SYNTHETIC_PRACTICE_SHA256 = "37b5f2a3872ec570bacd35d8e031bc8336c18db744989df332a58d827cc08399";
type DataGovernanceObject =
  | { kind: "split_contract"; value: SplitContract }
  | { kind: "transform_pipeline"; value: TransformPipelineContract }
  | { kind: "leakage_audit"; value: LeakageAuditReport };
const RECENT_PROJECTS_STORAGE_KEY = "ruflex.recent-projects.v1";
type RecentProject = { name: string; path: string };
type PendingDatasetWrite = {
  sessionId: string;
  sourceArtifactSha256: string;
  target: string;
  task: string;
  idColumns: string[];
  excludedColumns: string[];
  sourceFormat: "csv" | "xlsx";
  draftKind: "csv_text" | "file";
  draftRevision: number;
  datasetFingerprint?: string;
};

function loadRecentProjects(): RecentProject[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(RECENT_PROJECTS_STORAGE_KEY) ?? "[]");
    if (!Array.isArray(stored)) return [];
    return stored.filter((item): item is RecentProject =>
      Boolean(item) && typeof item === "object"
      && typeof item.name === "string" && item.name.trim().length > 0
      && typeof item.path === "string" && item.path.trim().length > 0,
    ).slice(0, 8);
  } catch {
    return [];
  }
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function App({ theme, setTheme }: { theme: StudioTheme; setTheme: (theme: StudioTheme) => void }) {
  const [project, setProject] = useState<ProjectSummary | null>(null);
  const [recentProjects, setRecentProjects] = useState<RecentProject[]>(loadRecentProjects);
  const [recentProjectError, setRecentProjectError] = useState<string | null>(null);
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [newProjectTemplate, setNewProjectTemplate] = useState<"empty" | "practice">("empty");
  const [description, setDescription] = useState("");
  const [readOnly, setReadOnly] = useState(false);
  const [status, setStatus] = useState(ui("Connecting to backend…", "Подключение к серверу…"));
  const [backendStatus, setBackendStatus] = useState<"checking" | "available" | "unavailable">("checking");
  const [backendHealthError, setBackendHealthError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [projectFormError, setProjectFormError] = useState<string | null>(null);
  const [projectLifecycleOperation, setProjectLifecycleOperation] = useState<"create" | "open" | "recent" | null>(null);
  const [projectWriteOperation, setProjectWriteOperation] = useState<"save" | "description" | null>(null);
  const [active, setActive] = useState("PROJECT");
  const [researchOpen, setResearchOpen] = useState(false);
  const [collapsed, setCollapsed] = useState<Record<Panels, boolean>>({
    explorer: true,
    inspector: true,
    bottom: true,
  });
  const [artifacts, setArtifacts] = useState<ArtifactRecord[]>([]);
  const [artifactsHydrationStatus, setArtifactsHydrationStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [artifactsHydrationError, setArtifactsHydrationError] = useState<string | null>(null);
  const [artifactsHydrationReload, setArtifactsHydrationReload] = useState(0);
  const [csvText, setCsvText] = useState(
    "entity_id,temperature,torque,target\na,10,20,0\nb,20,50,1\nc,30,80,1\n",
  );
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [dataset, setDataset] = useState<DatasetConfirmation | null>(null);
  const [datasetState, setDatasetState] = useState<DatasetState | null>(null);
  const [datasetStateStatus, setDatasetStateStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [datasetStateError, setDatasetStateError] = useState<string | null>(null);
  const [datasetStateReload, setDatasetStateReload] = useState(0);
  const [overviewContextStatus, setOverviewContextStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [overviewContextSessionId, setOverviewContextSessionId] = useState<string | null>(null);
  const [overviewContextError, setOverviewContextError] = useState<string | null>(null);
  const [overviewContextReload, setOverviewContextReload] = useState(0);
  const [pendingDatasetFile, setPendingDatasetFile] = useState<File | null>(null);
  const [pendingDatasetProfile, setPendingDatasetProfile] = useState<DatasetProfile | null>(null);
  const [inspectingDatasetFile, setInspectingDatasetFile] = useState(false);
  const [importingDatasetFile, setImportingDatasetFile] = useState(false);
  const [confirmingCsvDataset, setConfirmingCsvDataset] = useState(false);
  const [target, setTarget] = useState("target");
  const [task, setTask] = useState("binary_classification");
  const [idColumns, setIdColumns] = useState("");
  const [excludedColumns, setExcludedColumns] = useState("");
  const [intendedUse, setIntendedUse] = useState("New entities");
  const [noveltyAxis, setNoveltyAxis] = useState("entity");
  const [generalization, setGeneralization] =
    useState<GeneralizationResponse | null>(null);
  const [generalizationHydrationStatus, setGeneralizationHydrationStatus] =
    useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [generalizationHydrationError, setGeneralizationHydrationError] = useState<string | null>(null);
  const [generalizationHydrationReload, setGeneralizationHydrationReload] = useState(0);
  const [scopeField, setScopeField] = useState("");
  const [scopeCandidateValue, setScopeCandidateValue] = useState("");
  const [supportedScopeValues, setSupportedScopeValues] = useState("");
  const [forbiddenScopeValues, setForbiddenScopeValues] = useState("");
  const [unsupportedAction, setUnsupportedAction] = useState<"BLOCK" | "REVIEW">("BLOCK");
  const [scopeClassification, setScopeClassification] = useState<ScopeClassification | null>(null);
  const [fis, setFis] = useState<FISSpec | null>(null);
  const [fisEvaluation, setFisEvaluation] = useState<FISEvaluation | null>(
    null,
  );
  const [fisEvaluationStatus, setFisEvaluationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [fisEvaluationError, setFisEvaluationError] = useState<string | null>(null);
  const [fisEvaluationReload, setFisEvaluationReload] = useState(0);
  const [previousFisEvaluation, setPreviousFisEvaluation] =
    useState<FISEvaluation | null>(null);
  const [trainingRun, setTrainingRun] = useState<TrainingRun | null>(null);
  const [trainingRuns, setTrainingRuns] = useState<TrainingRun[]>([]);
  const [trainingRunsStatus, setTrainingRunsStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [trainingRunsError, setTrainingRunsError] = useState<string | null>(null);
  const [trainingRunsReload, setTrainingRunsReload] = useState(0);
  const [trainingStudy, setTrainingStudy] = useState<TrainingStudy | null>(null);
  const [trainingStudyStatus, setTrainingStudyStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [trainingStudyError, setTrainingStudyError] = useState<string | null>(null);
  const [trainingStudyReload, setTrainingStudyReload] = useState(0);
  const [stabilityAnalysis, setStabilityAnalysis] = useState<StudyStabilityAnalysis | null>(null);
  const [stabilityAnalysisHydrationStatus, setStabilityAnalysisHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [stabilityAnalysisHydrationError, setStabilityAnalysisHydrationError] = useState<string | null>(null);
  const [stabilityAnalysisHydrationReload, setStabilityAnalysisHydrationReload] = useState(0);
  const [stabilityGatePolicy, setStabilityGatePolicy] = useState<StabilityGatePolicy | null>(null);
  const [analysisEvaluation, setAnalysisEvaluation] = useState<AnalysisEvaluation | null>(null);
  const [analysisEvaluationStatus, setAnalysisEvaluationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [analysisEvaluationError, setAnalysisEvaluationError] = useState<string | null>(null);
  const [analysisEvaluationReload, setAnalysisEvaluationReload] = useState(0);
  const [validationPolicyEvidenceStatus, setValidationPolicyEvidenceStatus] = useState<"idle" | "loading" | "available" | "error">("idle");
  const [validationPolicyEvidenceError, setValidationPolicyEvidenceError] = useState<string | null>(null);
  const [validationPolicyEvidenceReload, setValidationPolicyEvidenceReload] = useState(0);
  const [analysisComparison, setAnalysisComparison] = useState<AnalysisComparison | null>(null);
  const [analysisComparisonHydrationStatus, setAnalysisComparisonHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [analysisComparisonHydrationError, setAnalysisComparisonHydrationError] = useState<string | null>(null);
  const [analysisComparisonHydrationReload, setAnalysisComparisonHydrationReload] = useState(0);
  const [calibrationTransform, setCalibrationTransform] = useState<CalibrationTransform | null>(null);
  const [decisionThreshold, setDecisionThreshold] = useState<DecisionThresholdPolicy | null>(null);
  const [finalTestEvaluation, setFinalTestEvaluation] = useState<FinalTestEvaluation | null>(null);
  const [finalTestEvidenceStatus, setFinalTestEvidenceStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [finalTestEvidenceError, setFinalTestEvidenceError] = useState<string | null>(null);
  const [finalTestEvidenceReload, setFinalTestEvidenceReload] = useState(0);
  const [sliceAnalysis, setSliceAnalysis] = useState<SliceAnalysis | null>(null);
  const [sliceAnalysisHydrationStatus, setSliceAnalysisHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [sliceAnalysisHydrationError, setSliceAnalysisHydrationError] = useState<string | null>(null);
  const [sliceAnalysisHydrationReload, setSliceAnalysisHydrationReload] = useState(0);
  const [treeEvidence, setTreeEvidence] = useState<TreePathEvidence | null>(null);
  const [treeEvidenceHydrationStatus, setTreeEvidenceHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [treeEvidenceHydrationError, setTreeEvidenceHydrationError] = useState<string | null>(null);
  const [treeEvidenceHydrationReload, setTreeEvidenceHydrationReload] = useState(0);
  const handleStabilityAnalysisChange = useCallback((analysis: StudyStabilityAnalysis | null) => {
    setStabilityAnalysis(analysis);
    setStabilityAnalysisHydrationStatus(analysis ? "available" : "none");
    setStabilityAnalysisHydrationError(null);
  }, []);
  const [explanation, setExplanation] = useState<ExplanationContract | null>(null);
  const [explanationHydrationStatus, setExplanationHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [explanationHydrationError, setExplanationHydrationError] = useState<string | null>(null);
  const [explanationHydrationReload, setExplanationHydrationReload] = useState(0);
  const [explanationCheck, setExplanationCheck] = useState<ExplanationCheck | null>(null);
  const [explanationCheckHydrationStatus, setExplanationCheckHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [explanationCheckHydrationError, setExplanationCheckHydrationError] = useState<string | null>(null);
  const [explanationCheckHydrationReload, setExplanationCheckHydrationReload] = useState(0);
  const [behaviorResult, setBehaviorResult] = useState<BehaviorSpecResult | null>(null);
  const [behaviorSpec, setBehaviorSpec] = useState<BehaviorSpec | null>(null);
  const [behaviorSpecResultStatus, setBehaviorSpecResultStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [behaviorSpecResultError, setBehaviorSpecResultError] = useState<string | null>(null);
  const [behaviorSpecResultReload, setBehaviorSpecResultReload] = useState(0);
  const [lineageBehaviorComparison, setLineageBehaviorComparison] = useState<BehaviorRevisionComparison | null>(null);
  const [selectivePolicy, setSelectivePolicy] = useState<SelectivePredictionPolicy | null>(null);
  const [reproducibility, setReproducibility] = useState<ExplanationReproducibilityAnalysis | null>(null);
  const [reproducibilityHydrationStatus, setReproducibilityHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [reproducibilityHydrationError, setReproducibilityHydrationError] = useState<string | null>(null);
  const [reproducibilityHydrationReload, setReproducibilityHydrationReload] = useState(0);
  const [exhaustive, setExhaustive] = useState<ExhaustiveLabResult | null>(null);
  const [exhaustiveHydrationStatus, setExhaustiveHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [exhaustiveHydrationError, setExhaustiveHydrationError] = useState<string | null>(null);
  const [exhaustiveHydrationReload, setExhaustiveHydrationReload] = useState(0);
  const [assurance, setAssurance] = useState<AssuranceCase | null>(null);
  const [assuranceHydrationStatus, setAssuranceHydrationStatus] = useState<"idle" | "loading" | "none" | "available" | "error">("idle");
  const [assuranceHydrationError, setAssuranceHydrationError] = useState<string | null>(null);
  const [assuranceHydrationReload, setAssuranceHydrationReload] = useState(0);
  const [verificationBundleRecord, setVerificationBundleRecord] = useState<VerificationBundle | null>(null);
  const [expertCorrection, setExpertCorrection] = useState<ExpertCorrectionRevision | null>(null);
  const [lineage, setLineage] = useState<LineageGraph | null>(null);
  const [lineageStatus, setLineageStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle");
  const [lineageError, setLineageError] = useState<string | null>(null);
  const [lineageObjectError, setLineageObjectError] = useState<string | null>(null);
  const [lineageRetryNode, setLineageRetryNode] = useState<LineageNode | null>(null);
  const [lineageReload, setLineageReload] = useState(0);
  const lineageOpenRequestRef = useRef(0);
  const [dataGovernanceObject, setDataGovernanceObject] = useState<DataGovernanceObject | null>(null);
  const [integrity, setIntegrity] = useState<ProjectIntegrityReport | null>(null);
  const [integrityStatus, setIntegrityStatus] = useState<"idle" | "loading" | "available" | "error">("idle");
  const [integrityError, setIntegrityError] = useState<string | null>(null);
  const [integrityReload, setIntegrityReload] = useState(0);
  const [selectedExpertCorrectionId, setSelectedExpertCorrectionId] = useState<string | null>(null);
  const datasetFileInputRef = useRef<HTMLInputElement>(null);
  const datasetFileSelectionId = useRef(0);
  const queuedDatasetInspectionRef = useRef<{ file: File; selectionId: number; sessionId: string } | null>(null);
  const projectSessionRef = useRef<string | null>(null);
  const projectLifecycleRequestRef = useRef(0);
  const projectLifecycleInFlightRef = useRef(false);
  const projectWriteInFlightRef = useRef(false);
  const backendHealthRequestRef = useRef(0);
  const csvInspectionRequestRef = useRef(0);
  const csvDraftRevisionRef = useRef(0);
  const csvSavedRevisionRef = useRef(0);
  const datasetMutationRequestRef = useRef(0);
  const datasetMutationInFlightRef = useRef(false);
  const pendingDatasetWriteRef = useRef<PendingDatasetWrite | null>(null);
  const generalizationMutationRequestRef = useRef(0);
  const generalizationMutationInFlightRef = useRef(false);
  const [generalizationMutationOperation, setGeneralizationMutationOperation] = useState<"declare" | "freeze" | null>(null);
  const scopeClassificationRequestRef = useRef(0);
  const artifactInventoryRequestRef = useRef(0);
  projectSessionRef.current = project?.session_id ?? null;
  function bindProjectSession<Arguments extends unknown[]>(sessionId: string, callback: (...args: Arguments) => void) {
    return (...args: Arguments) => {
      if (projectSessionRef.current === sessionId) callback(...args);
    };
  }
  function rememberRecentProject(value: ProjectSummary) {
    const next = [{ name: value.name, path: value.root }, ...recentProjects.filter((item) => item.path !== value.root)].slice(0, 8);
    setRecentProjects(next);
    setRecentProjectError(null);
    try { localStorage.setItem(RECENT_PROJECTS_STORAGE_KEY, JSON.stringify(next)); } catch { /* project open must not fail because browser storage is unavailable */ }
  }
  function forgetRecentProjects() {
    setRecentProjects([]);
    setRecentProjectError(null);
    try { localStorage.removeItem(RECENT_PROJECTS_STORAGE_KEY); } catch { /* keep the current session usable */ }
  }
  function forgetRecentProject(pathToForget: string) {
    const next = recentProjects.filter((item) => item.path !== pathToForget);
    setRecentProjects(next);
    setRecentProjectError(null);
    try { localStorage.setItem(RECENT_PROJECTS_STORAGE_KEY, JSON.stringify(next)); } catch { /* keep the current session usable */ }
  }
  function closeStaleProjectSession(sessionId: string) {
    void studioApi.closeProject(sessionId).catch(() => undefined);
  }
  async function checkBackendHealth() {
    const requestId = ++backendHealthRequestRef.current;
    setBackendStatus("checking");
    setBackendHealthError(null);
    setStatus(ui("Connecting to backend…", "Подключение к серверу…"));
    try {
      await studioApi.health();
      if (requestId !== backendHealthRequestRef.current) return;
      setBackendStatus("available");
      setStatus(ui("Backend connected", "Сервер подключён"));
    } catch (reason) {
      if (requestId !== backendHealthRequestRef.current) return;
      const message = reason instanceof Error ? reason.message : "Backend health check failed.";
      setBackendStatus("unavailable");
      setBackendHealthError(message);
      setStatus(ui("Backend unavailable", "Сервер недоступен"));
    }
  }
  async function openRecentProject(recent: RecentProject) {
    if (backendStatus !== "available" || projectLifecycleInFlightRef.current) return;
    projectLifecycleInFlightRef.current = true;
    setProjectLifecycleOperation("recent");
    const requestId = ++projectLifecycleRequestRef.current;
    setError(null);
    setRecentProjectError(null);
    try {
      const result = await studioApi.openProject(recent.path, readOnly);
      if (requestId !== projectLifecycleRequestRef.current) {
        closeStaleProjectSession(result.session_id);
        return;
      }
      setProject(result);
      setDescription(result.description ?? "");
      rememberRecentProject(result);
      setStatus(ui(`Opened ${result.name}`, `Открыт проект «${result.name}»`));
    } catch (reason) {
      if (requestId !== projectLifecycleRequestRef.current) return;
      if (reason instanceof ProductApiError) {
        setRecentProjectError(ui(`Could not reopen ${recent.path}: ${reason.message} If this project moved or was deleted, forget this entry or choose the folder again.`, `Не удалось открыть ${recent.path}: ${reason.message}`));
        return;
      }
      setError(reason instanceof Error ? reason.message : "Could not reopen this recent project.");
    } finally {
      projectLifecycleInFlightRef.current = false;
      setProjectLifecycleOperation(null);
    }
  }
  const refreshArtifactInventory = useCallback(async (sessionId: string) => {
    if (projectSessionRef.current !== sessionId) return;
    const requestId = ++artifactInventoryRequestRef.current;
    setArtifactsHydrationStatus("loading");
    setArtifactsHydrationError(null);
    try {
      const items = await studioApi.listArtifacts(sessionId);
      if (projectSessionRef.current !== sessionId || artifactInventoryRequestRef.current !== requestId) return;
      setArtifacts(items);
      setArtifactsHydrationStatus("loaded");
    } catch (reason) {
      if (projectSessionRef.current !== sessionId || artifactInventoryRequestRef.current !== requestId) return;
      setArtifacts([]);
      setArtifactsHydrationError(reason instanceof Error ? reason.message : "Project artifacts could not be verified.");
      setArtifactsHydrationStatus("error");
    }
  }, []);
  useEffect(() => {
    void checkBackendHealth();
  }, []);
  useEffect(() => {
    let active = true;
    if (!project) {
      artifactInventoryRequestRef.current += 1;
      setArtifacts([]);
      setArtifactsHydrationError(null);
      setArtifactsHydrationStatus("idle");
      return () => { active = false; };
    }
    const requestId = ++artifactInventoryRequestRef.current;
    setArtifacts([]);
    setArtifactsHydrationError(null);
    setArtifactsHydrationStatus("loading");
    studioApi.listArtifacts(project.session_id).then((items) => {
      if (!active || artifactInventoryRequestRef.current !== requestId) return;
      setArtifacts(items);
      setArtifactsHydrationStatus("loaded");
    }).catch((reason: unknown) => {
      if (!active || artifactInventoryRequestRef.current !== requestId) return;
      setArtifacts([]);
      setArtifactsHydrationError(reason instanceof Error ? reason.message : "Project artifacts could not be verified.");
      setArtifactsHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, artifactsHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setDatasetState(null);
      setDataset(null);
      setProfile(null);
      setDatasetStateStatus("idle");
      setDatasetStateError(null);
      setOverviewContextStatus("idle");
      setOverviewContextSessionId(null);
      setOverviewContextError(null);
      setFis(null);
      setFisEvaluation(null);
      setFisEvaluationStatus("idle");
      setFisEvaluationError(null);
      setPreviousFisEvaluation(null);
      setTrainingRun(null);
      setTrainingRuns([]);
      setTrainingRunsStatus("idle");
      setTrainingRunsError(null);
      setTrainingStudy(null);
      setTrainingStudyStatus("idle");
      setTrainingStudyError(null);
      setStabilityAnalysis(null);
      setStabilityAnalysisHydrationStatus("idle");
      setStabilityAnalysisHydrationError(null);
      setStabilityGatePolicy(null);
      setAnalysisEvaluation(null);
      setAnalysisEvaluationStatus("idle");
      setAnalysisEvaluationError(null);
      setValidationPolicyEvidenceStatus("idle");
      setValidationPolicyEvidenceError(null);
      setAnalysisComparison(null);
      setAnalysisComparisonHydrationStatus("idle");
      setAnalysisComparisonHydrationError(null);
      setCalibrationTransform(null);
      setDecisionThreshold(null);
      setFinalTestEvaluation(null);
      setFinalTestEvidenceStatus("idle");
      setFinalTestEvidenceError(null);
      setSliceAnalysis(null);
      setSliceAnalysisHydrationStatus("idle");
      setSliceAnalysisHydrationError(null);
      setTreeEvidence(null);
      setTreeEvidenceHydrationStatus("idle");
      setTreeEvidenceHydrationError(null);
      setExplanation(null);
      setExplanationHydrationStatus("idle");
      setExplanationHydrationError(null);
      setExplanationCheck(null);
      setExplanationCheckHydrationStatus("idle");
      setExplanationCheckHydrationError(null);
      setBehaviorSpec(null);
      setBehaviorResult(null);
      setBehaviorSpecResultStatus("idle");
      setBehaviorSpecResultError(null);
      setLineageBehaviorComparison(null);
      setSelectivePolicy(null);
      setReproducibility(null);
      setReproducibilityHydrationStatus("idle");
      setReproducibilityHydrationError(null);
      setExhaustive(null);
      setExhaustiveHydrationStatus("idle");
      setExhaustiveHydrationError(null);
      setAssurance(null);
      setAssuranceHydrationStatus("idle");
      setAssuranceHydrationError(null);
      setVerificationBundleRecord(null);
      setExpertCorrection(null);
      setGeneralization(null);
      setGeneralizationHydrationStatus("idle");
      setGeneralizationHydrationError(null);
      setScopeCandidateValue("");
      setScopeClassification(null);
      setLineage(null);
      setLineageStatus("idle");
      setLineageError(null);
      setLineageObjectError(null);
      setLineageRetryNode(null);
      setDataGovernanceObject(null);
      setIntegrity(null);
      setIntegrityStatus("idle");
      setIntegrityError(null);
      setSelectedExpertCorrectionId(null);
      return;
    }
    const newProjectSession = overviewContextSessionId !== project.session_id;
    setOverviewContextStatus("loading");
    setOverviewContextSessionId(project.session_id);
    setOverviewContextError(null);
    if (newProjectSession) {
      setDatasetState(null);
      setDataset(null);
      setProfile(null);
      setDatasetStateStatus("loading");
      setDatasetStateError(null);
      setTrainingRun(null);
      setTrainingRuns([]);
      setTrainingRunsStatus("loading");
      setTrainingRunsError(null);
      setTrainingStudy(null);
      setTrainingStudyStatus("loading");
      setTrainingStudyError(null);
      setStabilityGatePolicy(null);
      setCalibrationTransform(null);
      setDecisionThreshold(null);
      setSelectivePolicy(null);
      setValidationPolicyEvidenceStatus("loading");
      setValidationPolicyEvidenceError(null);
      setLineage(null);
      setLineageStatus("loading");
      setLineageError(null);
      setIntegrity(null);
      setIntegrityStatus("loading");
      setIntegrityError(null);
      setFisEvaluation(null);
      setFisEvaluationStatus("loading");
      setFisEvaluationError(null);
    }
    const resolveOptional = <T,>(request: Promise<T>) => request.then(
      (value) => ({ kind: "value" as const, value }),
      (reason: unknown) => reason instanceof ProductApiError && reason.status === 404
        ? ({ kind: "none" as const })
        : ({ kind: "error" as const, reason }),
    );
    Promise.all([
      resolveOptional(studioApi.getActiveFis(project.session_id)),
      resolveOptional(studioApi.getLatestTraining(project.session_id)),
    ]).then(([fisResult, runResult]) => {
      if (!active) return;
      if (fisResult.kind !== "error" || newProjectSession) setFis(fisResult.kind === "value" ? fisResult.value : null);
      if (runResult.kind !== "error" || newProjectSession) setTrainingRun((current) => runResult.kind === "value" ? (newProjectSession ? runResult.value : current ?? runResult.value) : null);
      const failures = [fisResult, runResult].filter((result) => result.kind === "error");
      if (failures.length) {
        const first = failures[0];
        setOverviewContextStatus("error");
        setOverviewContextError(first.kind === "error" && first.reason instanceof Error ? first.reason.message : "Saved project model/training context could not be verified.");
      } else {
        setOverviewContextStatus("loaded");
      }
    });
    return () => { active = false; };
  }, [project?.session_id, overviewContextReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setStabilityAnalysis(null);
      setStabilityAnalysisHydrationStatus("idle");
      setStabilityAnalysisHydrationError(null);
      return () => { active = false; };
    }
    setStabilityAnalysis(null);
    setStabilityAnalysisHydrationStatus("loading");
    setStabilityAnalysisHydrationError(null);
    studioApi.listStudyStabilityAnalyses(project.session_id).then((items) => {
      if (!active) return;
      const latest = items.at(-1) ?? null;
      setStabilityAnalysis(latest);
      setStabilityAnalysisHydrationStatus(latest ? "available" : "none");
    }).catch((reason: unknown) => {
      if (!active) return;
      setStabilityAnalysis(null);
      setStabilityAnalysisHydrationError(reason instanceof Error ? reason.message : "Saved StudyStabilityAnalysis could not be verified.");
      setStabilityAnalysisHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, stabilityAnalysisHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setTreeEvidence(null);
      setTreeEvidenceHydrationStatus("idle");
      setTreeEvidenceHydrationError(null);
      return () => { active = false; };
    }
    setTreeEvidence(null);
    setTreeEvidenceHydrationStatus("loading");
    setTreeEvidenceHydrationError(null);
    studioApi.getLatestTreePath(project.session_id).then((evidence) => {
      if (!active) return;
      setTreeEvidence(evidence);
      setTreeEvidenceHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setTreeEvidence(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setTreeEvidenceHydrationStatus("none");
        return;
      }
      setTreeEvidenceHydrationError(reason instanceof Error ? reason.message : "Saved TreePathEvidence could not be verified.");
      setTreeEvidenceHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, treeEvidenceHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setAnalysisComparison(null);
      setAnalysisComparisonHydrationStatus("idle");
      setAnalysisComparisonHydrationError(null);
      return () => { active = false; };
    }
    setAnalysisComparison(null);
    setAnalysisComparisonHydrationError(null);
    setAnalysisComparisonHydrationStatus("loading");
    studioApi.getLatestAnalysisComparison(project.session_id).then((value) => {
      if (!active) return;
      setAnalysisComparison(value);
      setAnalysisComparisonHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setAnalysisComparison(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setAnalysisComparisonHydrationStatus("none");
        return;
      }
      setAnalysisComparisonHydrationError(reason instanceof Error ? reason.message : "Saved validation comparison could not be verified.");
      setAnalysisComparisonHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, analysisComparisonHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setSliceAnalysis(null);
      setSliceAnalysisHydrationStatus("idle");
      setSliceAnalysisHydrationError(null);
      return () => { active = false; };
    }
    setSliceAnalysis(null);
    setSliceAnalysisHydrationError(null);
    setSliceAnalysisHydrationStatus("loading");
    studioApi.getLatestSliceAnalysis(project.session_id).then((value) => {
      if (!active) return;
      setSliceAnalysis(value);
      setSliceAnalysisHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setSliceAnalysis(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setSliceAnalysisHydrationStatus("none");
        return;
      }
      setSliceAnalysisHydrationError(reason instanceof Error ? reason.message : "Saved SliceAnalysis could not be verified.");
      setSliceAnalysisHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, sliceAnalysisHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) {
      setGeneralization(null);
      setGeneralizationHydrationStatus("idle");
      setGeneralizationHydrationError(null);
      return () => { active = false; };
    }
    setGeneralization(null);
    setGeneralizationHydrationError(null);
    setGeneralizationHydrationStatus("loading");
    studioApi.getActiveGeneralization(project.session_id).then((value) => {
      if (!active) return;
      setGeneralization(value);
      setGeneralizationHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setGeneralization(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setGeneralizationHydrationStatus("none");
        return;
      }
      setGeneralizationHydrationError(reason instanceof Error ? reason.message : "Saved GeneralizationContract could not be verified.");
      setGeneralizationHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, generalizationHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setExhaustive(null);
    setExhaustiveHydrationError(null);
    setExhaustiveHydrationStatus("loading");
    studioApi.getLatestExhaustiveLab(project.session_id).then((value) => {
      if (!active) return;
      setExhaustive(value);
      setExhaustiveHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setExhaustive(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setExhaustiveHydrationStatus("none");
        return;
      }
      setExhaustiveHydrationError(reason instanceof Error ? reason.message : "Saved exhaustive evidence could not be loaded.");
      setExhaustiveHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, exhaustiveHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setReproducibility(null);
    setReproducibilityHydrationError(null);
    setReproducibilityHydrationStatus("loading");
    studioApi.getLatestExplanationReproducibility(project.session_id).then((value) => {
      if (!active) return;
      setReproducibility(value);
      setReproducibilityHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setReproducibility(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setReproducibilityHydrationStatus("none");
        return;
      }
      setReproducibilityHydrationError(reason instanceof Error ? reason.message : "Saved reproducibility analysis could not be loaded.");
      setReproducibilityHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, reproducibilityHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setExplanation(null);
    setExplanationHydrationError(null);
    setExplanationHydrationStatus("loading");
    studioApi.getLatestExplanation(project.session_id).then((value) => {
      if (!active) return;
      setExplanation(value);
      setExplanationHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setExplanation(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setExplanationHydrationStatus("none");
        return;
      }
      setExplanationHydrationError(reason instanceof Error ? reason.message : "Saved explanation could not be loaded.");
      setExplanationHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, explanationHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setExplanationCheck(null);
    setExplanationCheckHydrationError(null);
    setExplanationCheckHydrationStatus("loading");
    studioApi.getLatestExplanationCheck(project.session_id).then((value) => {
      if (!active) return;
      setExplanationCheck(value);
      setExplanationCheckHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setExplanationCheck(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setExplanationCheckHydrationStatus("none");
        return;
      }
      setExplanationCheckHydrationError(reason instanceof Error ? reason.message : "Saved explanation check could not be loaded.");
      setExplanationCheckHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, explanationCheckHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setAssurance(null);
    setAssuranceHydrationError(null);
    setAssuranceHydrationStatus("loading");
    studioApi.getLatestAssuranceCase(project.session_id).then((result) => {
      if (!active) return;
      setAssurance(result);
      setAssuranceHydrationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setAssurance(null);
      if (reason instanceof ProductApiError && reason.status === 404) {
        setAssuranceHydrationStatus("none");
        return;
      }
      setAssuranceHydrationError(reason instanceof Error ? reason.message : "Saved AssuranceCase could not be loaded.");
      setAssuranceHydrationStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, assuranceHydrationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setBehaviorResult(null);
    setBehaviorSpec(null);
    setBehaviorSpecResultError(null);
    setBehaviorSpecResultStatus("loading");
    let resultLoaded = false;
    studioApi.getLatestBehaviorSpecResult(project.session_id).then(async (result) => {
      resultLoaded = true;
      const specs = await studioApi.listBehaviorSpecs(project.session_id);
      const spec = specs.find((candidate) => candidate.spec_id === result.spec_id);
      if (!spec) throw new Error(`Saved BehaviorSpec ${result.spec_id} referenced by result ${result.result_id} is missing.`);
      if (!active) return;
      setBehaviorResult(result);
      setBehaviorSpec(spec);
      setBehaviorSpecResultStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setBehaviorResult(null);
      setBehaviorSpec(null);
      if (!resultLoaded && reason instanceof ProductApiError && reason.status === 404) {
        setBehaviorSpecResultStatus("none");
        return;
      }
      setBehaviorSpecResultError(reason instanceof Error ? reason.message : "Saved BehaviorSpec evidence could not be loaded.");
      setBehaviorSpecResultStatus("error");
    });
    return () => { active = false; };
  }, [project?.session_id, behaviorSpecResultReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setFisEvaluation(null);
    setFisEvaluationStatus("loading");
    setFisEvaluationError(null);
    studioApi.getLatestFisTrace(project.session_id).then((evaluation) => {
      if (!active) return;
      setFisEvaluation(evaluation);
      setFisEvaluationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setFisEvaluation(null);
        setFisEvaluationStatus("none");
        return;
      }
      setFisEvaluationStatus("error");
      setFisEvaluationError(reason instanceof Error ? reason.message : "Saved FIS evaluation evidence could not be loaded.");
    });
    return () => { active = false; };
  }, [project?.session_id, fisEvaluationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setIntegrityStatus("loading");
    setIntegrityError(null);
    studioApi.getProjectIntegrity(project.session_id).then((report) => {
      if (!active) return;
      setIntegrity(report);
      setIntegrityStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      setIntegrityStatus("error");
      setIntegrityError(reason instanceof Error ? reason.message : "Project integrity could not be checked.");
    });
    return () => { active = false; };
  }, [project?.session_id, integrityReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setDatasetStateStatus("loading");
    setDatasetStateError(null);
    studioApi.getDatasetState(project.session_id).then((state) => {
      if (!active) return;
      const pendingWrite = pendingDatasetWriteRef.current;
      const pendingWriteMatches = pendingWrite?.sessionId === project.session_id
        && (
          pendingWrite.datasetFingerprint === state.contract.dataset_fingerprint
          || (
            pendingWrite.sourceArtifactSha256 === state.contract.source_artifact_sha256
            && pendingWrite.target === state.contract.target
            && pendingWrite.task === state.contract.task
            && pendingWrite.sourceFormat === state.contract.source_format
            && JSON.stringify(pendingWrite.idColumns) === JSON.stringify(state.contract.id_columns)
            && JSON.stringify(pendingWrite.excludedColumns) === JSON.stringify(state.contract.excluded_columns)
          )
        );
      if (pendingWriteMatches && pendingWrite) {
        const draftStillMatches = pendingWrite.draftKind === "csv_text"
          ? pendingWrite.draftRevision === csvDraftRevisionRef.current
          : pendingWrite.draftRevision === datasetFileSelectionId.current;
        if (draftStillMatches) {
          if (pendingWrite.draftKind === "file") {
            setPendingDatasetFile(null);
            setPendingDatasetProfile(null);
          }
          setError(null);
          setStatus(`The saved ${pendingWrite.sourceFormat.toUpperCase()} DatasetContract matches the pending request; its confirmation was restored.`);
        }
        pendingDatasetWriteRef.current = null;
      }
      setDatasetState(state);
      setProfile(state.profile);
      setDataset({ contract: state.contract, audit: state.audit });
      setTarget(state.contract.target);
      setTask(state.contract.task);
      setIdColumns(state.contract.id_columns.join(", "));
      setExcludedColumns(state.contract.excluded_columns.join(", "));
      setDatasetStateStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setDatasetState(null);
        setDataset(null);
        setProfile(null);
        setDatasetStateStatus("none");
        return;
      }
      setDatasetStateStatus("error");
      setDatasetStateError(reason instanceof Error ? reason.message : "Persisted DatasetContract could not be loaded.");
    });
    return () => { active = false; };
  }, [project?.session_id, datasetStateReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setTrainingStudyStatus("loading");
    setTrainingStudyError(null);
    studioApi.getLatestTrainingStudy(project.session_id).then((study) => {
      if (!active) return;
      setTrainingStudy(study);
      setTrainingStudyStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setTrainingStudy(null);
        setTrainingStudyStatus("none");
        return;
      }
      setTrainingStudyStatus("error");
      setTrainingStudyError(reason instanceof Error ? reason.message : "Saved TrainingStudy could not be restored.");
    });
    return () => { active = false; };
  }, [project?.session_id, trainingStudyReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setValidationPolicyEvidenceStatus("loading");
    setValidationPolicyEvidenceError(null);
    const optional = async <T,>(load: () => Promise<T>): Promise<{ value: T | null; error: string | null }> => {
      try {
        return { value: await load(), error: null };
      } catch (reason) {
        if (reason instanceof ProductApiError && reason.status === 404) return { value: null, error: null };
        return { value: null, error: reason instanceof Error ? reason.message : "Persisted policy evidence could not be loaded." };
      }
    };
    Promise.all([
      optional(() => studioApi.getLatestAnalysisCalibration(project.session_id)),
      optional(() => studioApi.getLatestAnalysisThreshold(project.session_id)),
      optional(() => studioApi.getLatestSelectivePolicy(project.session_id)),
      optional(() => studioApi.listStabilityGatePolicies(project.session_id)),
    ]).then(([calibration, threshold, selective, stabilityPolicies]) => {
      if (!active) return;
      setCalibrationTransform(calibration.value);
      setDecisionThreshold(threshold.value);
      setSelectivePolicy(selective.value);
      if (stabilityPolicies.value) setStabilityGatePolicy(stabilityPolicies.value.at(-1) ?? null);
      const errors = [calibration.error, threshold.error, selective.error, stabilityPolicies.error].filter((message): message is string => Boolean(message));
      if (errors.length) {
        setValidationPolicyEvidenceStatus("error");
        setValidationPolicyEvidenceError(errors.join(" · "));
      } else {
        setValidationPolicyEvidenceStatus("available");
      }
    });
    return () => { active = false; };
  }, [project?.session_id, validationPolicyEvidenceReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setAnalysisEvaluationStatus("loading");
    setAnalysisEvaluationError(null);
    studioApi.getLatestAnalysisEvaluation(project.session_id).then((evaluation) => {
      if (!active) return;
      setAnalysisEvaluation(evaluation);
      setAnalysisEvaluationStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setAnalysisEvaluation(null);
        setAnalysisEvaluationStatus("none");
        return;
      }
      setAnalysisEvaluationStatus("error");
      setAnalysisEvaluationError(reason instanceof Error ? reason.message : "Could not verify saved validation Evaluation.");
    });
    return () => { active = false; };
  }, [project?.session_id, analysisEvaluationReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setFinalTestEvidenceStatus("loading");
    setFinalTestEvidenceError(null);
    studioApi.getLatestFinalTestEvaluation(project.session_id).then((evaluation) => {
      if (!active) return;
      setFinalTestEvaluation(evaluation);
      setFinalTestEvidenceStatus("available");
    }).catch((reason: unknown) => {
      if (!active) return;
      if (reason instanceof ProductApiError && reason.status === 404) {
        setFinalTestEvaluation(null);
        setFinalTestEvidenceStatus("none");
        return;
      }
      setFinalTestEvidenceStatus("error");
      setFinalTestEvidenceError(reason instanceof Error ? reason.message : "Could not verify persisted final-test access.");
    });
    return () => { active = false; };
  }, [project?.session_id, finalTestEvidenceReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setTrainingRunsStatus("loading");
    setTrainingRunsError(null);
    studioApi.getTrainingRuns(project.session_id).then((runs) => {
      if (!active) return;
      setTrainingRuns(runs);
      setTrainingRunsStatus("loaded");
      const newest = [...runs].sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at))[0] ?? null;
      setTrainingRun((current) => current ?? newest);
    }).catch((reason: unknown) => {
      if (!active) return;
      setTrainingRunsStatus("error");
      setTrainingRunsError(reason instanceof Error ? reason.message : "Could not load saved training runs.");
    });
    return () => { active = false; };
  }, [project?.session_id, trainingRunsReload]);
  useEffect(() => {
    let active = true;
    if (!project) return () => { active = false; };
    setLineageStatus("loading");
    setLineageError(null);
    studioApi.getProjectLineage(project.session_id).then((graph) => {
      if (!active) return;
      setLineage(graph);
      setLineageStatus("loaded");
    }).catch((reason: unknown) => {
      if (!active) return;
      setLineageStatus("error");
      setLineageError(reason instanceof Error ? reason.message : "Persisted project lineage could not be loaded.");
    });
    return () => { active = false; };
  }, [
    project?.session_id,
    lineageReload,
    datasetState?.contract.dataset_fingerprint,
    fis?.semantic_hash,
    trainingRun?.run_id,
    trainingStudy?.study_id,
    analysisEvaluation?.evaluation_id,
    analysisComparison?.comparison_id,
    calibrationTransform?.calibration_id,
    decisionThreshold?.threshold_id,
    finalTestEvaluation?.final_test_id,
    sliceAnalysis?.analysis_id,
    treeEvidence?.evidence_id,
    explanation?.explanation_id,
    explanationCheck?.check_id,
    behaviorResult?.result_id,
    expertCorrection?.correction_id,
    generalization?.contract.contract_id,
    generalization?.contract.frozen_at,
  ]);
  useEffect(() => {
    const refresh = (event: Event) => {
      if ((event as CustomEvent<{session_id: string}>).detail?.session_id === project?.session_id) {
        setLineageReload(current => current + 1);
      }
    };
    window.addEventListener("ruflex:expert-evidence-updated", refresh);
    return () => window.removeEventListener("ruflex:expert-evidence-updated", refresh);
  }, [project?.session_id]);
  async function openLineageNode(node: LineageNode) {
    if (!project) return;
    const requestId = ++lineageOpenRequestRef.current;
    const sessionId = project.session_id;
    const isCurrent = () => requestId === lineageOpenRequestRef.current && projectSessionRef.current === sessionId;
    const commit = <T,>(setter: (value: T) => void, value: T) => {
      if (!isCurrent()) return false;
      setter(value);
      return true;
    };
    const objectId = node.object_id;
    const bindSavedRun = async (runId: string, evaluationId?: string) => {
      const savedRun = await studioApi.getTrainingRun(sessionId, runId);
      if (savedRun.run_id !== runId) throw new Error("Получена другая версия модели. Объект не открыт.");
      const savedEvaluation = evaluationId ? await studioApi.getAnalysisEvaluation(sessionId, evaluationId) : null;
      if (savedEvaluation && savedEvaluation.run_id !== savedRun.run_id) throw new Error("Связь оценки с моделью повреждена. Объект не открыт.");
      if (!isCurrent()) return false;
      setTrainingRun(savedRun);
      if (savedEvaluation) { setAnalysisEvaluation(savedEvaluation); setAnalysisEvaluationStatus("available"); }
      return true;
    };
    setError(null);
    setLineageObjectError(null);
    setLineageRetryNode(null);
    try {
      if (["expert_revision", "expert_model_artifact", "expert_batch"].includes(node.kind)) {
        const runId = node.bindings?.run_id;
        if (!runId) throw new Error("Не найдена привязка экспертного объекта к запуску.");
        const history = await studioApi.expertHistory(sessionId, runId);
        const revision = node.bindings?.revision_id || null;
        const savedRevision = history.revisions.find(item => item.revision_id === revision);
        if ((revision && !savedRevision) || (node.kind === "expert_revision" && (!revision || objectId !== revision))
            || (node.kind === "expert_model_artifact" && (!savedRevision || objectId !== savedRevision.model_sha256))) {
          throw new Error("Экспертная версия или артефакт не соответствует выбранному объекту.");
        }
        if (node.kind === "expert_batch") {
          const batches = await studioApi.expertBatches(sessionId, runId);
          if (objectId !== node.bindings?.batch_id || !batches.some(item => item.batch_id === node.bindings?.batch_id && item.revision_id === revision)) throw new Error("Связь пакета с экспертной версией повреждена.");
        }
        if (!await bindSavedRun(runId) || !isCurrent()) return;
        sessionStorage.setItem(`ruflex.expert.open:${project.project_id}:${runId}`,
          JSON.stringify({revision_id: revision, batch_id: node.bindings?.batch_id ?? null}));
      } else if (node.kind === "training_run" && objectId) {
        const value = await studioApi.getTrainingRun(sessionId, objectId);
        if (!commit(setTrainingRun, value)) return;
      } else if (node.kind === "fis" && objectId) {
        const revisions = await studioApi.getFisRevisions(sessionId);
        if (!isCurrent()) return;
        const spec = revisions.find((candidate) => candidate.fis_id === objectId);
        if (!spec) throw new Error(`FIS is no longer available: ${objectId}`);
        if (!commit(setFis, spec)) return;
      } else if (node.kind === "fis_revision") {
        const semanticHash = node.id.split(":").at(-1);
        const revisions = await studioApi.getFisRevisions(sessionId);
        if (!isCurrent()) return;
        const revision = revisions.find((candidate) => candidate.semantic_hash === semanticHash);
        if (!revision) throw new Error(`FIS revision is no longer available: ${semanticHash ?? node.id}`);
        if (!commit(setFis, revision)) return;
      } else if (node.kind === "study" && objectId) {
        const value = await studioApi.getTrainingStudy(sessionId, objectId);
        if (!await bindSavedRun(value.selected_run_id)) return;
        if (!commit(setTrainingStudy, value)) return;
        setTrainingStudyStatus("available");
      } else if (node.kind === "study_stability" && objectId) {
        const value = await studioApi.getStudyStabilityAnalysis(sessionId, objectId);
        const study = await studioApi.getTrainingStudy(sessionId, value.study_id);
        const threshold = value.class_threshold_id ? await studioApi.getAnalysisThreshold(sessionId, value.class_threshold_id) : null;
        if (!await bindSavedRun(value.selected_run_id, value.evaluation_id ?? undefined)) return;
        setTrainingStudy(study); setTrainingStudyStatus("available"); setDecisionThreshold(threshold);
        if (!commit(handleStabilityAnalysisChange, value)) return;
      } else if (node.kind === "evaluation" && objectId) {
        const value = await studioApi.getAnalysisEvaluation(sessionId, objectId);
        if (!await bindSavedRun(value.run_id)) return;
        if (!commit(setAnalysisEvaluation, value)) return;
        setAnalysisEvaluationStatus("available");
      } else if (node.kind === "calibration" && objectId) {
        const value = await studioApi.getAnalysisCalibration(sessionId, objectId);
        if (!await bindSavedRun(value.run_id, value.evaluation_id)) return;
        if (!commit(setCalibrationTransform, value)) return;
      } else if (node.kind === "decision_threshold" && objectId) {
        const value = await studioApi.getAnalysisThreshold(sessionId, objectId);
        const calibration = value.calibration_id ? await studioApi.getAnalysisCalibration(sessionId, value.calibration_id) : null;
        if (!await bindSavedRun(value.run_id, value.evaluation_id)) return;
        setCalibrationTransform(calibration);
        if (!commit(setDecisionThreshold, value)) return;
      } else if (node.kind === "stability_gate_policy" && objectId) {
        const value = await studioApi.getStabilityGatePolicy(sessionId, objectId);
        const analysis = await studioApi.getStudyStabilityAnalysis(sessionId, value.stability_analysis_id);
        const study = await studioApi.getTrainingStudy(sessionId, value.study_id);
        const threshold = value.class_threshold_id ? await studioApi.getAnalysisThreshold(sessionId, value.class_threshold_id) : null;
        if (!await bindSavedRun(value.selected_run_id, value.evaluation_id)) return;
        setTrainingStudy(study); setTrainingStudyStatus("available"); handleStabilityAnalysisChange(analysis); setDecisionThreshold(threshold);
        if (!commit(setStabilityGatePolicy, value)) return;
      } else if (node.kind === "selective_policy" && objectId) {
        const value = await studioApi.getSelectivePolicy(sessionId, objectId);
        const threshold = await studioApi.getAnalysisThreshold(sessionId, value.class_threshold_id);
        const calibration = value.calibration_id ? await studioApi.getAnalysisCalibration(sessionId, value.calibration_id) : null;
        if (!await bindSavedRun(value.run_id, value.evaluation_id)) return;
        setDecisionThreshold(threshold); setCalibrationTransform(calibration);
        if (!commit(setSelectivePolicy, value)) return;
      } else if (node.kind === "final_test_evaluation" && objectId) {
        const value = await studioApi.getFinalTestEvaluation(sessionId, objectId);
        const threshold = value.threshold_id ? await studioApi.getAnalysisThreshold(sessionId, value.threshold_id) : null;
        const calibration = value.calibration_id ? await studioApi.getAnalysisCalibration(sessionId, value.calibration_id) : null;
        if (!await bindSavedRun(value.run_id, value.evaluation_id)) return;
        setDecisionThreshold(threshold); setCalibrationTransform(calibration);
        if (!commit(setFinalTestEvaluation, value)) return;
        setFinalTestEvidenceStatus("available");
        setFinalTestEvidenceError(null);
      } else if (node.kind === "comparison" && objectId) {
        const value = await studioApi.getAnalysisComparison(sessionId, objectId);
        if (!commit(setAnalysisComparison, value)) return;
      } else if (node.kind === "slice_analysis" && objectId) {
        const value = await studioApi.getSliceAnalysis(sessionId, objectId);
        if (!await bindSavedRun(value.run_id, value.evaluation_id)) return;
        if (!commit(setSliceAnalysis, value)) return;
        setSliceAnalysisHydrationStatus("available");
      } else if (node.kind === "tree_path" && objectId) {
        const value = await studioApi.getTreePath(sessionId, objectId);
        if (!await bindSavedRun(value.run_id)) return;
        if (!commit(setTreeEvidence, value)) return;
        setTreeEvidenceHydrationStatus("available"); setTreeEvidenceHydrationError(null);
      } else if (node.kind === "explanation" && objectId) {
        const value = await studioApi.getExplanation(sessionId, objectId);
        if (!await bindSavedRun(value.run_id)) return;
        if (!commit(setExplanation, value)) return;
        setExplanationHydrationStatus("available"); setExplanationHydrationError(null);
      } else if (node.kind === "explanation_check" && objectId) {
        const value = await studioApi.getExplanationCheck(sessionId, objectId);
        const explanation = await studioApi.getExplanation(sessionId, value.explanation_id);
        if (!await bindSavedRun(explanation.run_id)) return;
        setExplanation(explanation);
        setExplanationHydrationStatus("available"); setExplanationHydrationError(null);
        if (!commit(setExplanationCheck, value)) return;
        setExplanationCheckHydrationStatus("available"); setExplanationCheckHydrationError(null);
      } else if (node.kind === "generalization_contract" && objectId) {
        const value = await studioApi.getGeneralization(sessionId, objectId);
        if (!commit(setGeneralization, value)) return;
        setScopeClassification(null);
      } else if (node.kind === "expert_correction" && objectId) {
        const correction = await studioApi.getExpertCorrection(sessionId, objectId);
        if (!isCurrent()) return;
        const revisions = await studioApi.getFisRevisions(sessionId);
        if (!isCurrent()) return;
        const resultRevision = revisions.find((revision) => revision.semantic_hash === correction.result_semantic_hash);
        if (resultRevision && !commit(setFis, resultRevision)) return;
        if (!commit(setExpertCorrection, correction)) return;
        setSelectedExpertCorrectionId(objectId);
      } else if (node.kind === "split_contract" && objectId) {
        const value = await studioApi.getSplitContract(sessionId, objectId);
        if (!commit(setDataGovernanceObject, { kind: "split_contract", value })) return;
      } else if (node.kind === "transform_pipeline" && objectId) {
        const value = await studioApi.getTransformPipeline(sessionId, objectId);
        if (!commit(setDataGovernanceObject, { kind: "transform_pipeline", value })) return;
      } else if (node.kind === "leakage_audit" && objectId) {
        const value = await studioApi.getLeakageAudit(sessionId, objectId);
        if (!commit(setDataGovernanceObject, { kind: "leakage_audit", value })) return;
      } else if (node.kind === "behavior_spec" && objectId) {
        const specs = await studioApi.listBehaviorSpecs(sessionId);
        if (!isCurrent()) return;
        const spec = specs.find((candidate) => candidate.spec_id === objectId);
        if (!spec) throw new Error(`BehaviorSpec is no longer available: ${objectId}`);
        if (spec.run_id && !await bindSavedRun(spec.run_id)) return;
        if (!commit(setBehaviorSpec, spec)) return;
        setBehaviorResult(null);
      } else if (node.kind === "behavior_spec_result" && objectId) {
        const results = await studioApi.listBehaviorResults(sessionId);
        if (!isCurrent()) return;
        const result = results.find((candidate) => candidate.result_id === objectId);
        if (!result) throw new Error(`BehaviorSpecResult is no longer available: ${objectId}`);
        const specs = await studioApi.listBehaviorSpecs(sessionId);
        if (!isCurrent()) return;
        const spec = specs.find((candidate) => candidate.spec_id === result.spec_id);
        if (!spec) throw new Error(`BehaviorSpec ${result.spec_id} for this result is no longer available`);
        if (result.run_id && !await bindSavedRun(result.run_id)) return;
        if (!commit(setBehaviorSpec, spec) || !commit(setBehaviorResult, result)) return;
      } else if (node.kind === "behavior_revision_comparison" && objectId) {
        const comparisons = await studioApi.listBehaviorRevisionComparisons(sessionId);
        if (!isCurrent()) return;
        const comparison = comparisons.find((candidate) => candidate.comparison_id === objectId);
        if (!comparison) throw new Error(`Behavior revision comparison is no longer available: ${objectId}`);
        if (!commit(setLineageBehaviorComparison, comparison)) return;
      } else if (node.kind === "assurance_case" && objectId) {
        const value = await studioApi.getAssuranceCase(sessionId, objectId);
        if (!commit(setAssurance, value)) return;
        setAssuranceHydrationStatus("available");
        setAssuranceHydrationError(null);
      } else if (node.kind === "verification_bundle" && objectId) {
        const value = await studioApi.getVerificationBundle(sessionId, objectId);
        if (!commit(setVerificationBundleRecord, value)) return;
      } else if (node.kind === "explanation_reproducibility" && objectId) {
        const value = await studioApi.getExplanationReproducibility(sessionId, objectId);
        if (!commit(setReproducibility, value)) return;
      } else if (node.kind === "exhaustive_lab" && objectId) {
        const value = await studioApi.getExhaustiveLabResult(sessionId, objectId);
        if (!commit(setExhaustive, value)) return;
      } else if (node.kind === "dataset") {
        if (!commit(setDataGovernanceObject, null)) return;
      }
      if (!isCurrent()) return;
      if (node.target === "STUDIES") setResearchOpen(false);
      setActive(node.target);
      setStatus(ui(`Opened lineage object: ${node.label}`, "Сохранённый объект открыт"));
    } catch (reason) {
      if (!isCurrent()) return;
      setLineageRetryNode(node);
      setLineageObjectError(reason instanceof Error ? reason.message : "Could not open the selected persisted object.");
      setError(reason instanceof Error ? reason.message : "Could not open lineage object");
    }
  }
  const toggle = (panel: Panels) =>
    setCollapsed((current) => ({ ...current, [panel]: !current[panel] }));
  async function submit(event: FormEvent, operation: "create" | "open") {
    event.preventDefault();
    if (backendStatus !== "available" || projectLifecycleInFlightRef.current) return;
    setProjectFormError(null);
    if (!path.trim()) {
      setProjectFormError(ui("Enter a project folder path before creating or opening a project.", "Укажите папку проекта."));
      return;
    }
    if (operation === "create" && !name.trim()) {
      setProjectFormError(ui("Enter a project name before creating a project.", "Укажите название проекта."));
      return;
    }
    projectLifecycleInFlightRef.current = true;
    setProjectLifecycleOperation(operation);
    const requestId = ++projectLifecycleRequestRef.current;
    let createdProject: ProjectSummary | null = null;
    setError(null);
    try {
      const result =
        operation === "create"
          ? await studioApi.createProject(path, name)
          : await studioApi.openProject(path, readOnly);
      if (operation === "create") createdProject = result;
      if (requestId !== projectLifecycleRequestRef.current) {
        closeStaleProjectSession(result.session_id);
        return;
      }
      if (operation === "create" && newProjectTemplate === "practice") {
        setStatus(ui("Saving practice dataset…", "Сохранение учебных данных…"));
        try {
          await studioApi.confirmCsv(result.session_id, SYNTHETIC_PRACTICE_CSV, "target", "binary_classification", ["entity_id"], []);
        } catch (writeError) {
          // A lost response does not authorize repeating the dataset write.
          // Reopen the exact saved contract before deciding whether setup failed.
          const recovered = await studioApi.getDatasetState(result.session_id).catch(() => null);
          if (recovered?.contract.source_artifact_sha256 !== SYNTHETIC_PRACTICE_SHA256
            || recovered.contract.target !== "target" || recovered.contract.task !== "binary_classification"
            || recovered.contract.id_columns.join(",") !== "entity_id") throw writeError;
        }
        const saved = await studioApi.getDatasetState(result.session_id);
        if (saved.contract.source_artifact_sha256 !== SYNTHETIC_PRACTICE_SHA256
          || saved.contract.target !== "target" || saved.contract.task !== "binary_classification"
          || saved.contract.id_columns.join(",") !== "entity_id") throw new Error("Saved practice DatasetContract does not match the declared template.");
        if (requestId !== projectLifecycleRequestRef.current) {
          closeStaleProjectSession(result.session_id);
          return;
        }
        setProject(result);
        setDataset({ contract: saved.contract, audit: saved.audit });
        setDatasetState(saved);
        setDatasetStateStatus("available");
        setDatasetStateError(null);
        setProfile(saved.profile);
        setCsvText(SYNTHETIC_PRACTICE_CSV);
        setTarget("target");
        setTask("binary_classification");
        setIdColumns("entity_id");
        setExcludedColumns("");
        setResearchOpen(false);
        setActive("STUDIES");
        rememberRecentProject(result);
        setStatus(ui("Practice project ready; choose a model", "Учебный проект готов — выберите модель"));
        return;
      }
      setProject(result);
      setDescription(result.description ?? "");
      rememberRecentProject(result);
      setStatus(ui(`${operation === "create" ? "Created" : "Opened"} ${result.name}`, `${operation === "create" ? "Создан" : "Открыт"} проект «${result.name}»`));
    } catch (reason) {
      if (requestId !== projectLifecycleRequestRef.current) return;
      const message = reason instanceof Error ? reason.message : "Unknown request failure";
      if (createdProject) {
        setProject(createdProject);
        rememberRecentProject(createdProject);
        setActive("DATA");
        setError(ui(`Project was created, but practice data could not be verified: ${message}. Review Data before training.`, `Проект создан, но учебные данные не подтверждены: ${message}. Проверьте раздел «Данные» перед обучением.`));
        return;
      }
      setProjectFormError(operation === "create" && message.includes("Refusing to create a project over an existing path:")
        ? ui("A project already exists at this path. Choose Open project to reopen it, or enter a different path.", "Проект в этой папке уже есть. Откройте его или выберите другую папку.")
        : message);
    } finally {
      projectLifecycleInFlightRef.current = false;
      setProjectLifecycleOperation(null);
    }
  }
  async function save() {
    if (!project || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || datasetMutationInFlightRef.current) return;
    const sessionId = project.session_id;
    projectWriteInFlightRef.current = true;
    setProjectWriteOperation("save");
    setError(null);
    try {
      const result = await studioApi.saveProject(sessionId);
      if (projectSessionRef.current !== sessionId) return;
      setProject(result);
      setStatus(ui(`Saved ${result.name}`, `Сохранён проект «${result.name}»`));
    } catch (reason) {
      if (projectSessionRef.current !== sessionId) return;
      setError(
        reason instanceof Error ? reason.message : "Unknown request failure",
      );
    } finally {
      projectWriteInFlightRef.current = false;
      setProjectWriteOperation(null);
    }
  }
  async function updateDescription() {
    if (!project || project.read_only || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || datasetMutationInFlightRef.current) return;
    const sessionId = project.session_id;
    projectWriteInFlightRef.current = true;
    setProjectWriteOperation("description");
    try {
      const result = await studioApi.updateProjectMetadata(
        sessionId,
        description,
      );
      if (projectSessionRef.current !== sessionId) return;
      setProject(result);
      setStatus(ui(`Updated ${result.name}`, `Обновлён проект «${result.name}»`));
    } catch (reason) {
      if (projectSessionRef.current !== sessionId) return;
      setError(
        reason instanceof Error ? reason.message : "Unknown request failure",
      );
    } finally {
      projectWriteInFlightRef.current = false;
      setProjectWriteOperation(null);
    }
  }
  async function close() {
    if (projectLifecycleInFlightRef.current || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || datasetMutationInFlightRef.current) return;
    const requestId = ++projectLifecycleRequestRef.current;
    datasetFileSelectionId.current += 1;
    queuedDatasetInspectionRef.current = null;
    csvInspectionRequestRef.current += 1;
    datasetMutationRequestRef.current += 1;
    generalizationMutationRequestRef.current += 1;
    scopeClassificationRequestRef.current += 1;
    if (project) {
      try {
        await studioApi.closeProject(project.session_id);
      } catch {
        /* cleanup is best effort for a local session */
      }
    }
    if (requestId !== projectLifecycleRequestRef.current) return;
    setProject(null);
    if (active === "HISTORY") setActive("PROJECT");
    setDatasetState(null);
    setPendingDatasetFile(null);
    setPendingDatasetProfile(null);
    setIdColumns("");
    setExcludedColumns("");
    pendingDatasetWriteRef.current = null;
    setInspectingDatasetFile(false);
    setImportingDatasetFile(false);
    setConfirmingCsvDataset(false);
    csvDraftRevisionRef.current = 0;
    csvSavedRevisionRef.current = 0;
    setFis(null);
    setFisEvaluation(null);
    setPreviousFisEvaluation(null);
    setTrainingRun(null);
    setTrainingStudy(null);
    setAnalysisEvaluation(null);
    setAnalysisComparison(null);
    setCalibrationTransform(null);
    setDecisionThreshold(null);
    setGeneralization(null);
    setLineage(null);
    setStatus(ui("Project closed", "Проект закрыт"));
  }
  // Preview is read-only; explicit continuation below is the persistence boundary.
  useEffect(() => {
    if (active !== "DATA" || !project || pendingDatasetFile || profile || (csvDraftRevisionRef.current === 0 && datasetState)
      || !["none", "available"].includes(datasetStateStatus)) return;
    const timer = window.setTimeout(() => { void inspectCsv(); }, 450);
    return () => window.clearTimeout(timer);
  }, [active, project?.session_id, csvText, pendingDatasetFile, profile, datasetStateStatus]);

  async function inspectCsv() {
    if (!project || (datasetStateStatus !== "none" && datasetStateStatus !== "available")) return;
    const requestId = ++csvInspectionRequestRef.current;
    const sessionId = project.session_id;
    const isCurrent = () => requestId === csvInspectionRequestRef.current && projectSessionRef.current === sessionId;
    try {
      const inspected = (await studioApi.inspectCsv(sessionId, csvText)).profile;
      if (!isCurrent()) return;
      const availableColumns = new Set(inspected.columns.map((column) => column.name));
      const retainedRoles = (value: string) => value.split(",").map((column) => column.trim()).filter((column) => availableColumns.has(column));
      setProfile(inspected);
      setError(null);
      setTarget((current) => availableColumns.has(current) ? current : "");
      setIdColumns((current) => retainedRoles(current).join(", ") || inspected.id_candidates.join(", "));
      setExcludedColumns((current) => retainedRoles(current).join(", "));
      setStatus(ui("Dataset schema inspected", "Структура данных проверена"));
    } catch (reason) {
      if (!isCurrent()) return;
      setError(
        reason instanceof Error ? reason.message : "Dataset inspection failed",
      );
    }
  }
  function updateCsvText(value: string) {
    csvInspectionRequestRef.current += 1;
    csvDraftRevisionRef.current += 1;
    if (pendingDatasetFile) {
      datasetFileSelectionId.current += 1;
      queuedDatasetInspectionRef.current = null;
      setPendingDatasetFile(null);
      setPendingDatasetProfile(null);
      setInspectingDatasetFile(false);
      setTarget("");
      setIdColumns("");
      setExcludedColumns("");
      setStatus(ui("CSV changed; file selection cleared. Inspect the CSV before confirming", "CSV изменён. Проверьте данные перед сохранением."));
    }
    setCsvText(value);
    if (profile) {
      setProfile(null);
      setError(null);
      setStatus(ui("CSV changed; inspect again before confirming", "CSV изменён. Повторите проверку."));
    }
  }
  function columnRole(name: string): "target" | "id" | "excluded" | "feature" {
    if (name === target) return "target";
    if (idColumns.split(",").some((column) => column.trim() === name)) return "id";
    if (excludedColumns.split(",").some((column) => column.trim() === name)) return "excluded";
    return "feature";
  }
  function assignColumnRole(name: string, role: "target" | "id" | "excluded" | "feature") {
    const withoutName = (value: string) => value.split(",").map((column) => column.trim()).filter((column) => column && column !== name);
    const ids = withoutName(idColumns);
    const excluded = withoutName(excludedColumns);
    if (role === "target") setTarget(name);
    else if (target === name) setTarget("");
    if (role === "id") ids.push(name);
    if (role === "excluded") excluded.push(name);
    setIdColumns(ids.join(", "));
    setExcludedColumns(excluded.join(", "));
  }
  async function confirmCsv() {
    if (!project || datasetMutationInFlightRef.current || confirmingCsvDataset || importingDatasetFile || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || (datasetStateStatus !== "none" && datasetStateStatus !== "available")) return;
    datasetMutationInFlightRef.current = true;
    csvInspectionRequestRef.current += 1;
    const requestId = ++datasetMutationRequestRef.current;
    const sessionId = project.session_id;
    const previousDatasetFingerprint = datasetState?.contract.dataset_fingerprint ?? null;
    const draftProfile = profile;
    const isCurrent = () => requestId === datasetMutationRequestRef.current && projectSessionRef.current === sessionId;
    setConfirmingCsvDataset(true);
    setDatasetStateStatus("loading");
    setError(null);
    setStatus(ui("Saving dataset contract", "Сохранение данных…"));
    let confirmationResponseReceived = false;
    let sourceArtifactSha256: string | null = null;
    const requestedIdColumns = idColumns.split(",").map((column) => column.trim()).filter(Boolean);
    const requestedExcludedColumns = excludedColumns.split(",").map((column) => column.trim()).filter(Boolean);
    try {
      const csvBytes = new TextEncoder().encode(csvText);
      const digestBuffer = new Uint8Array(csvBytes.byteLength);
      digestBuffer.set(csvBytes);
      sourceArtifactSha256 = await sha256Hex(digestBuffer.buffer);
      if (!isCurrent()) return;
      pendingDatasetWriteRef.current = {
        sessionId,
        sourceArtifactSha256,
        target,
        task,
        idColumns: requestedIdColumns,
        excludedColumns: requestedExcludedColumns,
        sourceFormat: "csv",
        draftKind: "csv_text",
        draftRevision: csvDraftRevisionRef.current,
      };
      const confirmed = await studioApi.confirmCsv(
        sessionId,
        csvText,
        target,
        task,
        requestedIdColumns,
        requestedExcludedColumns,
      );
      confirmationResponseReceived = true;
      if (!isCurrent()) return;
      setDataset(confirmed);
      const persisted = await studioApi.getDatasetState(sessionId);
      if (!isCurrent()) return;
      setDatasetState(persisted);
      setProfile(persisted.profile);
      setDatasetStateStatus("available");
      csvSavedRevisionRef.current = csvDraftRevisionRef.current;
      await refreshArtifactInventory(sessionId);
      setStatus(ui("Dataset bytes, profile, contract and audit saved", "Набор данных сохранён"));
      return true;
    } catch (reason) {
      if (!isCurrent()) return;
      if (!confirmationResponseReceived && sourceArtifactSha256) {
        try {
          const persisted = await studioApi.getDatasetState(sessionId);
          if (!isCurrent()) return;
          const sameContract = persisted.contract.source_artifact_sha256 === sourceArtifactSha256
            && persisted.contract.target === target
            && persisted.contract.task === task
            && JSON.stringify(persisted.contract.id_columns) === JSON.stringify(requestedIdColumns)
            && JSON.stringify(persisted.contract.excluded_columns) === JSON.stringify(requestedExcludedColumns)
            && persisted.contract.source_format === "csv";
          setDatasetState(persisted);
          setDataset({ contract: persisted.contract, audit: persisted.audit });
          setProfile(persisted.profile);
          setDatasetStateStatus("available");
          setDatasetStateError(null);
          if (sameContract) {
            csvSavedRevisionRef.current = csvDraftRevisionRef.current;
            setError(null);
            setStatus("The CSV DatasetContract was saved; restored confirmation after the response was lost");
            void refreshArtifactInventory(sessionId);
            return true;
          }
          if (reason instanceof ProductApiError && reason.status === 422
            && persisted.contract.dataset_fingerprint === previousDatasetFingerprint) {
            pendingDatasetWriteRef.current = null;
            setProfile(draftProfile);
            setError(reason.message);
            setStatus("Dataset confirmation rejected; correct the draft roles and retry");
            return;
          }
          setError("The confirmation response was lost and the saved DatasetContract does not match the current CSV and settings. No second confirmation was sent; review the saved dataset.");
          setStatus("CSV confirmation outcome could not be matched to the saved dataset");
          return;
        } catch (readReason) {
          if (reason instanceof ProductApiError && reason.status === 422
            && previousDatasetFingerprint === null
            && readReason instanceof ProductApiError && readReason.status === 404) {
            pendingDatasetWriteRef.current = null;
            setDatasetState(null);
            setDataset(null);
            setDatasetStateStatus("none");
            setDatasetStateError(null);
            setError(reason.message);
            setStatus("Dataset confirmation rejected; correct the draft roles and retry");
            return;
          }
          /* Fall through to the explicit retry state if the persisted state cannot be read either. */
        }
      }
      setDatasetStateStatus("error");
      setDatasetStateError(reason instanceof Error ? reason.message : "Dataset state could not be confirmed.");
      setError(
        reason instanceof Error
          ? reason.message
          : "Dataset confirmation failed",
      );
    } finally {
      datasetMutationInFlightRef.current = false;
      if (isCurrent()) setConfirmingCsvDataset(false);
    }
  }
  function selectDatasetFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!project || project.read_only || datasetMutationInFlightRef.current) return;
    const selectionId = ++datasetFileSelectionId.current;
    queuedDatasetInspectionRef.current = null;
    setInspectingDatasetFile(false);
    if (file && file.size > MAX_DATASET_UPLOAD_BYTES) {
      setPendingDatasetFile(null);
      setPendingDatasetProfile(null);
      setError("Dataset file exceeds the 5 MB import limit. Choose a smaller CSV or XLSX file.");
      setStatus(ui("Oversized file was not read or uploaded", "Файл слишком большой; импорт не выполнен."));
      return;
    }
    setPendingDatasetFile(file ?? null);
    setPendingDatasetProfile(null);
    setError(null);
    if (!file) return;
    csvInspectionRequestRef.current += 1;
    const selection = { file, selectionId, sessionId: project.session_id };
    if (datasetStateStatus !== "none" && datasetStateStatus !== "available") {
      // Keep only the latest selection until persisted dataset state is verified.
      // A failed hydration must remain fail-closed until the user retries it.
      queuedDatasetInspectionRef.current = selection;
      setStatus(ui(`Selected ${file.name}; waiting for the dataset check`, `Файл ${file.name} ожидает проверки состояния данных`));
      return;
    }
    void inspectSelectedDatasetFile(selection);
  }
  useEffect(() => {
    const selection = queuedDatasetInspectionRef.current;
    if (!selection) return;
    if (selection.selectionId !== datasetFileSelectionId.current || selection.sessionId !== projectSessionRef.current) {
      queuedDatasetInspectionRef.current = null;
      return;
    }
    if (!project || selection.sessionId !== project.session_id || project.read_only || selection.file !== pendingDatasetFile) return;
    if (datasetStateStatus !== "none" && datasetStateStatus !== "available") return;
    queuedDatasetInspectionRef.current = null;
    void inspectSelectedDatasetFile(selection);
  }, [project?.session_id, datasetStateStatus, pendingDatasetFile]);

  async function inspectSelectedDatasetFile({ file, selectionId, sessionId }: { file: File; selectionId: number; sessionId: string }) {
    const isCurrent = () => selectionId === datasetFileSelectionId.current && projectSessionRef.current === sessionId;
    if (!isCurrent()) return;
    csvInspectionRequestRef.current += 1;
    setProfile(null);
    setTarget("");
    setIdColumns("");
    setExcludedColumns("");
    setInspectingDatasetFile(true);
    setStatus(ui(`Inspecting ${file.name} without saving it`, `Чтение файла ${file.name}…`));
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (!isCurrent()) return;
      let binary = "";
      for (const byte of bytes) binary += String.fromCharCode(byte);
      const inspected = await studioApi.inspectDatasetFile(sessionId, file.name, btoa(binary));
      if (!isCurrent()) return;
      setPendingDatasetProfile(inspected.profile);
      setStatus(ui(`${file.name} inspected; choose a target and confirm to save`, `Файл ${file.name} прочитан. Выберите цель и импортируйте.`));
    } catch (reason) {
      if (!isCurrent()) return;
      setError(reason instanceof Error ? reason.message : "Dataset file inspection failed");
      setStatus(ui(`${file.name} could not be inspected`, `Не удалось прочитать ${file.name}`));
    } finally {
      if (isCurrent()) setInspectingDatasetFile(false);
    }
  }
  async function importDatasetFile() {
    if (datasetMutationInFlightRef.current || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || importingDatasetFile || confirmingCsvDataset || inspectingDatasetFile || !project || !pendingDatasetFile || !pendingDatasetProfile || !target.trim() || (datasetStateStatus !== "none" && datasetStateStatus !== "available")) return;
    datasetMutationInFlightRef.current = true;
    csvInspectionRequestRef.current += 1;
    const requestId = ++datasetMutationRequestRef.current;
    const sessionId = project.session_id;
    const previousDatasetFingerprint = datasetState?.contract.dataset_fingerprint ?? null;
    const isCurrent = () => requestId === datasetMutationRequestRef.current && projectSessionRef.current === sessionId;
    const file = pendingDatasetFile;
    setImportingDatasetFile(true);
    setDatasetStateStatus("loading");
    setError(null);
    setStatus(ui(`Importing ${file.name}`, `Импорт ${file.name}…`));
    let importResponseReceived = false;
    let sourceArtifactSha256: string | null = null;
    const requestedIdColumns = idColumns.split(",").map((column) => column.trim()).filter(Boolean);
    const requestedExcludedColumns = excludedColumns.split(",").map((column) => column.trim()).filter(Boolean);
    try {
      const fileBytes = await file.arrayBuffer();
      const bytes = new Uint8Array(fileBytes);
      if (!isCurrent()) return;
      sourceArtifactSha256 = await sha256Hex(fileBytes);
      pendingDatasetWriteRef.current = {
        sessionId,
        sourceArtifactSha256,
        target,
        task,
        idColumns: requestedIdColumns,
        excludedColumns: requestedExcludedColumns,
        sourceFormat: file.name.toLowerCase().endsWith(".xlsx") ? "xlsx" : "csv",
        draftKind: "file",
        draftRevision: datasetFileSelectionId.current,
      };
      let binary = "";
      for (const byte of bytes) binary += String.fromCharCode(byte);
      const confirmed = await studioApi.importDataset(
        sessionId,
        file.name,
        btoa(binary),
        target,
        task,
        requestedIdColumns,
        requestedExcludedColumns,
      );
      importResponseReceived = true;
      if (!isCurrent()) return;
      if (pendingDatasetWriteRef.current?.sessionId === sessionId
        && pendingDatasetWriteRef.current.draftRevision === datasetFileSelectionId.current) {
        pendingDatasetWriteRef.current.datasetFingerprint = confirmed.contract.dataset_fingerprint;
      }
      setDataset(confirmed);
      const persisted = await studioApi.getDatasetState(sessionId);
      if (!isCurrent()) return;
      setDatasetState(persisted);
      setDatasetStateStatus("available");
      setProfile(persisted.profile);
      await refreshArtifactInventory(sessionId);
      setStatus(ui(`${file.name} saved as a verified dataset artifact`, `Файл ${file.name} сохранён`));
      csvSavedRevisionRef.current = csvDraftRevisionRef.current;
      setPendingDatasetFile(null);
      setPendingDatasetProfile(null);
      pendingDatasetWriteRef.current = null;
      setError(null);
      return true;
    } catch (reason) {
      if (!isCurrent()) return;
      if (!importResponseReceived && sourceArtifactSha256) {
        try {
          const persisted = await studioApi.getDatasetState(sessionId);
          if (!isCurrent()) return;
          const sameContract = persisted.contract.source_artifact_sha256 === sourceArtifactSha256
            && persisted.contract.target === target
            && persisted.contract.task === task
            && JSON.stringify(persisted.contract.id_columns) === JSON.stringify(requestedIdColumns)
            && JSON.stringify(persisted.contract.excluded_columns) === JSON.stringify(requestedExcludedColumns);
          setDatasetState(persisted);
          setDataset({ contract: persisted.contract, audit: persisted.audit });
          setProfile(persisted.profile);
          setDatasetStateStatus("available");
          setDatasetStateError(null);
          if (sameContract) {
            const pendingWrite = pendingDatasetWriteRef.current;
            pendingDatasetWriteRef.current = null;
            if (pendingWrite?.draftKind === "file"
              && pendingWrite?.draftRevision === datasetFileSelectionId.current) {
              setPendingDatasetFile(null);
              setPendingDatasetProfile(null);
            }
            setError(null);
            setStatus(`${file.name} is present in the project; restored its confirmation after the upload response was lost`);
            csvSavedRevisionRef.current = csvDraftRevisionRef.current;
            void refreshArtifactInventory(sessionId);
            return true;
          }
          if (reason instanceof ProductApiError && reason.status === 422
            && persisted.contract.dataset_fingerprint === previousDatasetFingerprint) {
            pendingDatasetWriteRef.current = null;
            setError(reason.message);
            setStatus("Dataset import rejected; correct the draft roles and retry");
            return;
          }
          setError("The upload response was lost and the saved DatasetContract does not match this file and target. The file was not uploaded again; review the saved dataset before retrying.");
          setStatus("Upload outcome could not be matched to the saved dataset");
          return;
        } catch (readReason) {
          if (reason instanceof ProductApiError && reason.status === 422
            && previousDatasetFingerprint === null
            && readReason instanceof ProductApiError && readReason.status === 404) {
            pendingDatasetWriteRef.current = null;
            setDatasetState(null);
            setDataset(null);
            setDatasetStateStatus("none");
            setDatasetStateError(null);
            setError(reason.message);
            setStatus("Dataset import rejected; correct the draft roles and retry");
            return;
          }
          /* Fall through to the explicit retry state if the persisted state cannot be read either. */
        }
      }
      setDatasetStateStatus("error");
      setDatasetStateError(reason instanceof Error ? reason.message : "Imported dataset state could not be restored.");
      setError(reason instanceof Error ? reason.message : "Dataset file import failed");
    } finally {
      datasetMutationInFlightRef.current = false;
      if (isCurrent()) setImportingDatasetFile(false);
    }
  }
  async function continueFromData() {
    if (!project || project.read_only || backendStatus !== "available" || datasetMutationInFlightRef.current) return;
    const sessionId = project.session_id;
    const list = (value: string) => value.split(",").map((name) => name.trim()).filter(Boolean);
    const current = datasetState?.contract;
    const unchanged = current && !pendingDatasetFile
      && csvSavedRevisionRef.current === csvDraftRevisionRef.current
      && current.target === target && current.task === task
      && JSON.stringify(current.id_columns) === JSON.stringify(list(idColumns))
      && JSON.stringify(current.excluded_columns) === JSON.stringify(list(excludedColumns));
    // A reopened/file dataset is not represented by the default CSV editor.
    // Never replace that source with the editor example when only roles changed.
    if (!unchanged && current && !pendingDatasetFile && csvSavedRevisionRef.current === csvDraftRevisionRef.current) {
      const bytes = new TextEncoder().encode(csvText);
      if (await sha256Hex(bytes.buffer) !== current.source_artifact_sha256) {
        setError(ui("To change this saved file's roles, select the original file again or paste the replacement CSV. The saved data were not changed.", "Чтобы изменить роли сохранённого файла, выберите исходный файл повторно или вставьте новый CSV. Сохранённые данные не изменены."));
        return;
      }
    }
    if (projectSessionRef.current !== sessionId) return;
    if (unchanged || await (pendingDatasetFile ? importDatasetFile() : confirmCsv())) {
      if (projectSessionRef.current === sessionId) { setResearchOpen(false); setActive("STUDIES"); }
    }
  }

  async function createGeneralization() {
    if (!project || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || datasetMutationInFlightRef.current) return;
    generalizationMutationInFlightRef.current = true;
    setGeneralizationMutationOperation("declare");
    const requestId = ++generalizationMutationRequestRef.current;
    const sessionId = project.session_id;
    const isCurrent = () => requestId === generalizationMutationRequestRef.current && projectSessionRef.current === sessionId;
    try {
      const field = scopeField || datasetState?.contract.id_columns[0] || datasetState?.contract.feature_columns[0] || "";
      const parseValues = (value: string) => value.split(",").map((item) => item.trim()).filter(Boolean);
      const supported = parseValues(supportedScopeValues);
      const forbidden = parseValues(forbiddenScopeValues);
      const created = await studioApi.createGeneralization(
        sessionId,
        intendedUse,
        noveltyAxis,
        {
          supportedScope: field && supported.length ? [{ field, operator: "in", value: supported, rationale: "Declared supported deployment scope" }] : [],
          forbiddenScope: field && forbidden.length ? [{ field, operator: "in", value: forbidden, rationale: "Declared forbidden deployment scope" }] : [],
          unsupportedAction,
        },
      );
      if (!isCurrent()) return;
      setGeneralization(created);
      setGeneralizationHydrationStatus("available");
      setGeneralizationHydrationError(null);
      setScopeClassification(null);
      setStatus(ui("Generalization contract declared", "Область применения сохранена"));
    } catch (reason) {
      if (!isCurrent()) return;
      setError(
        reason instanceof Error
          ? reason.message
          : "Generalization declaration failed",
      );
    } finally {
      generalizationMutationInFlightRef.current = false;
      setGeneralizationMutationOperation(null);
    }
  }
  async function freezeGeneralization() {
    if (!project || !generalization || projectWriteInFlightRef.current || generalizationMutationInFlightRef.current || datasetMutationInFlightRef.current) return;
    generalizationMutationInFlightRef.current = true;
    setGeneralizationMutationOperation("freeze");
    const requestId = ++generalizationMutationRequestRef.current;
    const sessionId = project.session_id;
    const contractId = generalization.contract.contract_id;
    const isCurrent = () => requestId === generalizationMutationRequestRef.current && projectSessionRef.current === sessionId;
    try {
      const frozen = await studioApi.freezeGeneralization(sessionId, contractId);
      if (!isCurrent()) return;
      setGeneralization(frozen);
      setGeneralizationHydrationStatus("available");
      setGeneralizationHydrationError(null);
      setStatus(ui("Generalization contract frozen", "Область применения зафиксирована"));
    } catch (reason) {
      if (!isCurrent()) return;
      setError(
        reason instanceof Error
          ? reason.message
          : "Generalization freeze failed",
      );
    } finally {
      generalizationMutationInFlightRef.current = false;
      setGeneralizationMutationOperation(null);
    }
  }
  async function checkScope(candidateMode: "preview" | "candidate") {
    if (!project || generalizationHydrationStatus !== "available" || !generalization || !datasetState?.preview.length) return;
    const requestId = ++scopeClassificationRequestRef.current;
    const sessionId = project.session_id;
    const contractId = generalization.contract.contract_id;
    const isCurrent = () => requestId === scopeClassificationRequestRef.current && projectSessionRef.current === sessionId;
    try {
      const metadata = { ...datasetState.preview[0] };
      if (candidateMode === "candidate") {
        const field = scopeField || datasetState.contract.id_columns[0] || datasetState.contract.feature_columns[0] || "";
        if (!field) throw new Error("Choose a scope field first.");
        if (!scopeCandidateValue.trim()) throw new Error("Enter a candidate scope value.");
        const sourceValue = metadata[field];
        const numericCandidate = Number(scopeCandidateValue);
        metadata[field] = typeof sourceValue === "number" && Number.isFinite(numericCandidate)
          ? numericCandidate
          : scopeCandidateValue.trim();
      }
      const result = await studioApi.classifyGeneralizationScope(sessionId, contractId, metadata);
      if (!isCurrent()) return;
      setScopeClassification(result);
      setStatus(candidateMode === "candidate" ? "Candidate classified against declared generalization scope" : "Preview row classified against declared generalization scope");
    } catch (reason) {
      if (!isCurrent()) return;
      setError(reason instanceof Error ? reason.message : "Scope classification failed");
    }
  }
  const inspector = project ? (
    <>
      <strong className="inspector-project-name">{project.name}</strong>
      <details className="project-technical-details" open={uiLanguage === "en"}><summary>{ui("Project identity", "Сведения о проекте")}</summary>
      <dl className="properties-list">
        <dt>{ui("Project ID", "ID проекта")}</dt>
        <dd>ID: {project.project_id}</dd>
        <dt>{ui("Schema", "Версия схемы")}</dt>
        <dd>v{project.schema_version}</dd>
        <dt>{ui("Location", "Папка")}</dt>
        <dd className="mono">{project.root}</dd>
      </dl></details>
      <label className="field-label">
        {ui("Description", "Описание")}
        <TextInput
          aria-label={ui("Description", "Описание")}
          value={description}
          disabled={project.read_only || projectWriteOperation !== null || generalizationMutationOperation !== null || confirmingCsvDataset || importingDatasetFile}
          onUpdate={setDescription}
          placeholder={ui("Project description", "Описание проекта")}
        />
      </label>
      <Button
        view="outlined"
        size="m"
        disabled={project.read_only || projectWriteOperation !== null || generalizationMutationOperation !== null || confirmingCsvDataset || importingDatasetFile}
        onClick={updateDescription}
        data-ruflex-action="project.description.update"
      >
        {projectWriteOperation === "description" ? ui("Updating description…", "Сохранение описания…") : ui("Update description", "Сохранить описание")}
      </Button>
      <p className="property-description">
        {ui("Description:", "Сохранено:")} {project.description ?? ui("None", "Нет")}
      </p>
      <details className="artifact-details" data-testid="technical-project-files" open={uiLanguage === "en"}>
        <summary>{ui("Artifacts", "Служебные файлы проекта")}{artifactsHydrationStatus === "loaded" ? ` · ${artifacts.length}` : ""}</summary>
        {artifactsHydrationStatus === "loading" && <span role="status">{ui("Loading project artifacts…", "Загрузка файлов…")}</span>}
        {artifactsHydrationStatus === "error" && <div className="error" role="alert" data-testid="artifact-hydration-error"><span>{ui("Project artifacts could not be verified. ", "Не удалось проверить файлы проекта. ")}{artifactsHydrationError}</span><Button view="outlined" size="s" onClick={() => setArtifactsHydrationReload((current) => current + 1)}>{ui("Retry artifact list", "Повторить загрузку файлов")}</Button></div>}
        {artifactsHydrationStatus === "loaded" && artifacts.length ? (
          <ul className="artifact-inventory" data-testid="artifact-inventory">
            {artifacts.map((artifact) => (
              <li key={artifact.sha256}>
                <strong>{artifact.original_name || ui("Unnamed artifact", "Файл без имени")}</strong>
                <span>{artifact.source_kind} · {artifact.size_bytes.toLocaleString()} {ui("bytes", "байт")}</span>
                <code>SHA-256 {artifact.sha256}</code>
              </li>
            ))}
          </ul>
        ) : artifactsHydrationStatus === "loaded" ? (
          <span>{ui("No immutable artifacts yet.", "Сохранённых файлов пока нет.")}</span>
        ) : null}
      </details>
      {integrityStatus === "available" && integrity?.status === "PASS" && (
        <details className="project-integrity-summary" data-testid="project-integrity">
          <summary>{ui("Project checks", "Состояние проекта")} · <StatusBadge tone="success">PASS</StatusBadge></summary>
          <p>{ui(`${integrity.checked_objects} saved objects checked.`, `Проверено объектов: ${integrity.checked_objects}.`)}</p>
          <p>{integrity.scientific_note}</p>
        </details>
      )}
    </>
  ) : (
    <EmptyState title={ui("No selection", "Ничего не выбрано")}>
      {ui("Open a project to inspect canonical properties.", "Откройте проект, чтобы посмотреть его свойства.")}
    </EmptyState>
  );
  const explorer = (
    <ProjectExplorer
      projectName={project?.name}
      emptyProjectVerified={overviewContextStatus === "loaded" && datasetStateStatus === "none"}
      dataset={datasetState}
      fis={fis}
      trainingRun={trainingRun}
      trainingStudy={trainingStudy}
      stabilityAnalysis={stabilityAnalysis}
      stabilityAnalysisHydrationStatus={stabilityAnalysisHydrationStatus}
      stabilityAnalysisHydrationError={stabilityAnalysisHydrationError}
      onRetryStabilityAnalysis={() => setStabilityAnalysisHydrationReload((current) => current + 1)}
      stabilityGatePolicy={stabilityGatePolicy}
      evaluation={fisEvaluation}
      evaluationStatus={fisEvaluationStatus}
      evaluationError={fisEvaluationError}
      onRetryEvaluation={() => setFisEvaluationReload((current) => current + 1)}
      analysisEvaluation={analysisEvaluation}
      analysisComparison={analysisComparison}
      calibrationTransform={calibrationTransform}
      decisionThreshold={decisionThreshold}
      finalTestEvaluation={finalTestEvaluation}
      lineage={overviewContextSessionId === project?.session_id ? lineage : null}
      lineageStatus={overviewContextSessionId === project?.session_id ? lineageStatus : "loading"}
      lineageError={lineageError}
      onRetryLineage={() => setLineageReload((current) => current + 1)}
      trainingRuns={trainingRuns}
      sliceAnalysis={sliceAnalysis}
      generalization={generalization}
      treeEvidence={treeEvidence}
      treeEvidenceHydrationStatus={treeEvidenceHydrationStatus}
      treeEvidenceHydrationError={treeEvidenceHydrationError}
      onRetryTreeEvidence={() => setTreeEvidenceHydrationReload((current) => current + 1)}
      explanation={explanation}
      explanationCheck={explanationCheck}
      behaviorResult={behaviorResult}
      reproducibility={reproducibility}
      exhaustive={exhaustive}
      assurance={assurance}
      expertCorrection={expertCorrection}
      artifacts={artifacts}
      selected={active}
      onSelect={(section) => { if (section === "STUDIES") setResearchOpen(false); setActive(section); }}
    />
  );
  const datasetStateResolved = datasetStateStatus === "none" || datasetStateStatus === "available";
  const dataNextBlock = !project ? ui("Open a project", "Откройте проект")
    : project.read_only ? ui("Read-only project", "Проект открыт только для чтения")
    : backendStatus !== "available" ? ui("Backend unavailable", "Сервер недоступен")
    : !datasetStateResolved ? ui("Verify the saved dataset first", "Дождитесь проверки сохранённых данных")
    : importingDatasetFile || confirmingCsvDataset || inspectingDatasetFile ? ui("Preparing data…", "Подготовка данных…")
    : !target.trim() ? ui("Choose the target column", "Укажите целевой столбец")
    : !(pendingDatasetFile ? pendingDatasetProfile : profile) ? ui("Inspect the source first", "Дождитесь проверки источника")
    : null;
  const dataNextFooter = project && active === "DATA" ? (
    <div className="data-next-step" data-testid="data-next-step">
      <div className="data-next-state" id="data-next-reason" role="status">
        <strong>{dataNextBlock ?? ui("Next step", "Следующий шаг")}</strong>
        <small>{dataNextBlock ? ui("Review the data and project status above.", "Проверьте данные и состояние проекта.") : ui("Data changes are saved before continuing. Training stays manual.", "Данные сохраняются перед переходом. Обучение — по вашей команде.")}</small>
      </div>
      <Button view="action" data-ruflex-action="dataset.continue" aria-describedby="data-next-reason" disabled={dataNextBlock !== null} onClick={continueFromData}>
        {importingDatasetFile || confirmingCsvDataset ? ui("Preparing data…", "Подготовка данных…") : ui("Next: choose a model", "Далее: выбрать модель")}
      </Button>
    </div>
  ) : null;
  return (
    <AppShell
      theme={theme}
      setTheme={setTheme}
      active={active}
      setActive={(section) => { if (section === "STUDIES") setResearchOpen(false); setActive(section); }}
      researchActive={active === "STUDIES" && researchOpen}
      onOpenResearch={() => { setResearchOpen(true); setActive("STUDIES"); }}
      onOpenHistory={() => { setResearchOpen(false); setActive("HISTORY"); }}
      workspaceFooter={dataNextFooter}
      explorer={explorer}
      explorerCollapsed={collapsed.explorer}
      toggleExplorer={() => toggle("explorer")}
      inspectorCollapsed={collapsed.inspector}
      toggleInspector={() => toggle("inspector")}
      bottomCollapsed={collapsed.bottom}
      toggleBottom={() => toggle("bottom")}
      projectName={project?.name}
      readOnly={project?.read_only}
      saving={projectWriteOperation === "save"}
      saveDisabled={projectWriteOperation !== null || generalizationMutationOperation !== null || confirmingCsvDataset || importingDatasetFile}
      closeDisabled={projectLifecycleOperation !== null || projectWriteOperation !== null || generalizationMutationOperation !== null || confirmingCsvDataset || importingDatasetFile}
      status={status}
      error={error}
      onSave={save}
      onClose={close}
      inspector={inspector}
    >
      {(!project || active !== "PROJECT") && <div className="workspace-header">
        <div><h1>{project ? active === "STUDIES" && researchOpen ? ui("Research", "Исследования") : ui(WORKBENCH_TITLES_EN[active] ?? active, WORKBENCH_TITLES_RU[active] ?? active) : ui("Create or open a RuFLEX project", "Проекты")}</h1>{project && (active === "STUDIES" && researchOpen ? <p>{ui("Comparative experiments on a shared split", "Сравнительные эксперименты на общем разбиении")}</p> : WORKBENCH_DESCRIPTIONS[active] && <p>{ui(...WORKBENCH_DESCRIPTIONS[active])}</p>)}</div>
      </div>}
      {!project ? (
        <section className="project-start">
          <section className="mint-hero mint-landing-hero"><div><span className="eyebrow">RuFLEX Studio · Mint</span><h2>{ui("From data to explainable models", "От данных к объяснимым моделям")}</h2><p>{ui("Create a project or return to your saved work.", "Создайте проект или вернитесь к сохранённой работе.")}</p></div><RibbonArtwork/></section>
          <form onSubmit={(event) => submit(event, "create")}>
            <label className="field-label">
              {ui("Project path", "Папка проекта")}
              <TextInput
                aria-label={ui("Project path", "Папка проекта")}
                value={path}
                onUpdate={(value) => { setPath(value); setProjectFormError(null); }}
                placeholder={ui("/path/to/Pump-01", "C:\\RuFLEX_Projects\\Demo01")}
              />
            </label>
            <div className="project-action-grid">
              <section className="project-intent create-intent">
                <div className="intent-art"><WorkbenchMark kind={newProjectTemplate === "practice" ? "data" : "project"}/></div>
                <div className="intent-fields">
            <label className="field-label">
              {ui("Project name", "Название проекта")}
              <TextInput
                aria-label={ui("Project name", "Название проекта")}
                value={name}
                onUpdate={(value) => { setName(value); setProjectFormError(null); }}
                placeholder="Pump-01"
              />
            </label>
            <div className="project-template-choice"><div>
            <label className="field-label">
              {ui("New project type", "Тип нового проекта")}
              <select aria-label={ui("New project type", "Тип нового проекта")} value={newProjectTemplate} onChange={(event) => setNewProjectTemplate(event.target.value as "empty" | "practice")} disabled={projectLifecycleOperation !== null}>
                <option value="empty">{ui("Empty project", "Пустой проект")}</option>
                <option value="practice">{ui("Practice project · saved 80-row dataset", "Учебный проект · сохранённые данные (80 строк)")}</option>
              </select>
            </label>
            {newProjectTemplate === "practice" && <p className="property-description">{ui("80 synthetic rows. Training and final test remain manual.", "80 синтетических строк. Обучение и финальный тест запускаются отдельно.")}</p>}
            </div></div>
                </div>
                <button className="project-action primary" type="submit" data-ruflex-action="project.create" aria-label={ui("Create project", "Создать проект")} disabled={backendStatus !== "available" || projectLifecycleOperation !== null}>
                  <strong>{projectLifecycleOperation === "create" ? ui("Creating project…", "Создание…") : ui("Create project", "Создать проект")}</strong><span aria-hidden="true">↗</span>
                </button>
              </section>
              <section className="project-intent open-intent">
                <div className="intent-art"><WorkbenchMark kind="open"/></div>
                <div className="intent-fields">
            <label className="check-label">
              <input
                aria-label={ui("Read-only", "Только чтение")}
                type="checkbox"
                checked={readOnly}
                onChange={(event) => setReadOnly(event.target.checked)}
              />{" "}
              {ui("Open read-only", "Открыть только для чтения")}
            </label>
                </div>
                <button className="project-action" type="button" data-ruflex-action="project.open" aria-label={ui("Open project", "Открыть проект")} disabled={backendStatus !== "available" || projectLifecycleOperation !== null} onClick={(event) => submit(event as unknown as FormEvent, "open")}>
                  <strong>{projectLifecycleOperation === "open" ? ui("Opening project…", "Открытие…") : ui("Open project", "Открыть проект")}</strong><span aria-hidden="true">↗</span>
                </button>
              </section>
            </div>
          </form>
          {projectFormError && <div className="error" role="alert" data-testid="project-form-error">{projectFormError}</div>}
          {recentProjects.length > 0 && <section className="recent-projects" aria-label={ui("Recent projects", "Недавние проекты")}>
            <div className="recent-projects-heading"><strong>{ui("Recent projects", "Недавние проекты")}</strong><Button view="outlined" size="s" type="button" onClick={forgetRecentProjects}>{ui("Forget history", "Очистить историю")}</Button></div>
            <div className="recent-project-list">{recentProjects.map((recent) => <div key={recent.path} className="recent-project-row">
              <button type="button" className="recent-project-item" onClick={() => void openRecentProject(recent)} disabled={backendStatus !== "available" || projectLifecycleOperation !== null}>
                <span>{recent.name}</span><small title={recent.path}>{recent.path}</small>
              </button>
              <Button view="outlined" size="s" type="button" aria-label={ui(`Forget ${recent.name}`, `Убрать ${recent.name} из истории`)} onClick={() => forgetRecentProject(recent.path)}>{ui("Forget", "Убрать")}</Button>
            </div>)}</div>
            {recentProjectError && <p className="error" role="alert">{recentProjectError}</p>}
            <p className="property-description">{ui("Stored only in this browser on this device. Opening uses the current read-only setting.", "История хранится в браузере. При открытии применяется выбранный режим чтения.")}</p>
          </section>}
          {backendStatus === "unavailable" && <div className="error" role="alert" data-testid="backend-unavailable">
            <strong>{ui("The RuFLEX backend is unavailable.", "Сервер RuFLEX недоступен.")}</strong>
            <p>{backendHealthError ?? ui("Projects cannot be opened until the backend responds.", "Пока сервер не ответит, проект открыть нельзя.")}</p>
            <Button view="outlined" type="button" onClick={() => void checkBackendHealth()}>{ui("Retry backend connection", "Повторить подключение")}</Button>
          </div>}
          {backendStatus === "checking" && <p role="status">{ui("Checking connection to the RuFLEX backend…", "Проверка подключения…")}</p>}
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
        </section>
      ) : active === "DATA" ? (
        <section className="feature-workspace data-workspace">
          <WorkspaceSectionNav items={[{ id: "mint-data-source", label: ui("Source", "Источник") }, { id: "mint-data-schema", label: ui("Schema", "Схема") }, ...(!!dataset && datasetStateResolved ? [{ id: "mint-data-statistics", label: ui("Statistics · TRAIN", "Статистика · TRAIN") }] : []), ...(!!dataset ? [{ id: "mint-data-scope", label: ui("Scope", "Область применения") }] : [])]}/>
          {datasetStateStatus === "available" && datasetState && <div className="mint-metric-strip" aria-label={ui("Confirmed dataset summary", "Сводка сохранённых данных")}>
            <div><span>{ui("Rows", "Строк в наборе")}</span><strong>{datasetState.profile.row_count}</strong></div>
            <div><span>{ui("Model features", "Признаков модели")}</span><strong>{datasetState.contract.feature_columns.length}</strong></div>
            <div><span>{ui("Target column", "Целевой столбец")}</span><strong className="mint-metric-text">{datasetState.contract.target}</strong></div>
          </div>}
          {project.read_only && <div className="info-message" role="status">{ui("Read-only project: saved data and evidence can be inspected, but dataset imports and contract changes are disabled. Close and reopen the project writable to make changes.", "Режим чтения: импорт и изменение данных недоступны. Для правок откройте проект с разрешением на запись.")}</div>}
          {datasetStateStatus === "loading" && <div role="status">{ui("Checking for a persisted DatasetContract before enabling import or confirmation…", "Проверка сохранённого набора данных…")}</div>}
          {datasetStateStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not verify persisted dataset state.", "Не удалось проверить сохранённые данные.")}</strong><p>{datasetStateError ?? "No empty-dataset state is inferred from this failure."}</p><Button view="outlined" onClick={() => setDatasetStateReload((current) => current + 1)}>{ui("Retry dataset check", "Повторить проверку данных")}</Button></div>}
          {dataGovernanceObject && <section className="data-governance-inspector" aria-label={ui("Selected data provenance object", "Выбранный объект происхождения данных")}>
            <div className="evidence-check-header"><div><span className="eyebrow">{ui("OPENED FROM PROJECT LINEAGE", "Из истории проекта")}</span><h3>{dataGovernanceObject.kind === "split_contract" ? "Frozen split membership" : dataGovernanceObject.kind === "transform_pipeline" ? "Train-only transform pipeline" : "Data leakage audit"}</h3></div>
              {dataGovernanceObject.kind === "leakage_audit" && <StatusBadge tone={dataGovernanceObject.value.status === "FAIL" ? "danger" : dataGovernanceObject.value.status === "WARN" ? "warning" : "success"}>{dataGovernanceObject.value.status}</StatusBadge>}
              {dataGovernanceObject.kind !== "leakage_audit" && <StatusBadge tone="success">{ui("FROZEN", "Зафиксировано")}</StatusBadge>}
            </div>
            {dataGovernanceObject.kind === "split_contract" && <>
              <p>{dataGovernanceObject.value.family}{ui(" split · seed ", " Разбиение · зерно ")}{dataGovernanceObject.value.split_seed}{ui(" · validation ", " · валидация ")}{Math.round(dataGovernanceObject.value.validation_fraction * 100)}{ui("% · test ", "% · тест ")}{Math.round(dataGovernanceObject.value.test_fraction * 100)}%</p>
              <div className="data-role-counts">{(["train", "validation", "test"] as const).map((role) => <div key={role}><span>{role === "test" ? "Locked test" : role}</span><strong>{dataGovernanceObject.value.role_source_rows[role].length}{ui(" rows", " Строк")}</strong><code>{dataGovernanceObject.value.role_identity_hashes[role].slice(0, 16)}…</code></div>)}</div>
              <p className="scientific-note">{dataGovernanceObject.value.scientific_note}</p>
            </>}
            {dataGovernanceObject.kind === "transform_pipeline" && <>
              <p>{ui("Fit role: ", "Подгонка на выборке: ")}<strong>{dataGovernanceObject.value.fit_role}</strong> · {dataGovernanceObject.value.feature_order.length}{ui(" ordered features", " Признаков по порядку")}</p>
              <ol className="data-governance-steps">{dataGovernanceObject.value.steps.map((step, index) => <li key={`${step.step_type}-${index}`}><strong>{step.step_type}</strong>{ui(" · fit on ", " · подгонка на ")}{step.fit_role} · {step.input_columns.join(", ")} → {step.output_columns.join(", ")}</li>)}</ol>
              <p>{ui("Preprocessing artifact SHA-256: ", "SHA-256 файла предобработки: ")}<code>{dataGovernanceObject.value.preprocessing_artifact_sha256}</code></p>
              <p className="scientific-note">{dataGovernanceObject.value.scientific_note}</p>
            </>}
            {dataGovernanceObject.kind === "leakage_audit" && <>
              <p>{dataGovernanceObject.value.rigor_profile} · {dataGovernanceObject.value.findings.length}{ui(" finding(s)", " замечаний")}</p>
              {dataGovernanceObject.value.findings.length ? <ul className="data-governance-findings">{dataGovernanceObject.value.findings.map((finding, index) => <li key={`${finding.code}-${index}`}><strong>{finding.severity.toUpperCase()} · {finding.code}</strong><span>{finding.remediation}</span></li>)}</ul> : <p>{ui("No structural findings were recorded.", "Структурных замечаний нет.")}</p>}
              <p className="scientific-note">{dataGovernanceObject.value.scientific_note}</p>
            </>}
          </section>}
          <div className="data-layout" id="mint-data-source" tabIndex={-1}>
            <div className="data-editor mint-surface">
              <div className="data-import-bar"><div className="data-import-title"><WorkbenchMark kind="data"/><div><strong>{ui("Dataset", "Набор данных")}</strong>{datasetState && <small>{datasetState.profile.row_count} {ui("rows", "строк")} · {datasetState.contract.feature_columns.length} {ui("features", "признаков")}</small>}</div></div><div className="form-actions">
                <input
                  ref={datasetFileInputRef}
                  aria-label={ui("Dataset CSV or XLSX file", "Файл CSV или XLSX")}
                  type="file"
                  accept=".csv,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                  hidden
                  onChange={selectDatasetFile}
                />
                <Button
                  view="outlined"
                  disabled={!datasetStateResolved || project.read_only || inspectingDatasetFile || importingDatasetFile || confirmingCsvDataset}
                  onClick={() => datasetFileInputRef.current?.click()}
                  data-ruflex-action="dataset.import"
                >
                  {inspectingDatasetFile ? ui("Inspecting file…", "Проверка файла…") : importingDatasetFile ? ui("Importing…", "Импорт…") : ui("Import CSV / XLSX", "Выбрать CSV / XLSX")}
                </Button>
              </div></div>
          {datasetState && (
            <section className="saved-dataset-preview">
              <h2>{ui("Stored dataset preview", "Сохранённые данные")}</h2>
              <DatasetPreviewPlot dataset={datasetState} theme={theme}/>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      {Object.keys(datasetState.preview[0] ?? {}).map(
                        (column) => (
                          <th key={column} scope="col" className={column === datasetState.contract.target ? "target-column" : undefined}>{column}{column === datasetState.contract.target && <small className="column-role-label">{ui("Target", "Цель")}</small>}</th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {datasetState.preview.slice(0, 12).map((row, index) => (
                      <tr key={index}>
                        {Object.keys(datasetState.preview[0] ?? {}).map(
                          (column) => (
                            <td key={column} className={column === datasetState.contract.target ? "target-column" : undefined}>{String(row[column] ?? "∅")}</td>
                          ),
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
              <DatasetLibrary disabled={project.read_only || !datasetStateResolved || importingDatasetFile || confirmingCsvDataset} onLoad={(item) => {
                updateCsvText(item.csv);
                setTarget(item.target);
                setTask(item.task);
                setIdColumns(item.idColumns.join(", "));
                setExcludedColumns("");
                setStatus("Учебный набор подставлен в черновик. Проверьте данные и нажмите «Далее».");
              }} />
              {!dataset && datasetStateStatus === "none" && !pendingDatasetFile && <div className="info-message" role="status">{ui("This CSV is an editable draft only; inspect it and confirm the dataset contract to save it.", "Это черновик. Проверьте данные и сохраните набор.")}</div>}
              {(datasetStateStatus === "none" || datasetStateStatus === "available" && (datasetState?.profile.row_count ?? 0) <= 3) && !project.read_only && <div className="info-message" role="group" aria-label={ui("Synthetic practice dataset", "Учебный набор данных")}>
                <p>{ui("80 synthetic practice rows; not research evidence. The three-row draft is for inspecting roles.", "80 синтетических учебных строк. Черновик из трёх строк — для проверки ролей.")}</p>
                <Button view="outlined" disabled={importingDatasetFile || confirmingCsvDataset} onClick={() => {
                  updateCsvText(SYNTHETIC_PRACTICE_CSV);
                  setTarget("target");
                  setTask("binary_classification");
                  setIdColumns("entity_id");
                  setExcludedColumns("");
                  setStatus(ui("Synthetic practice draft loaded; inspect and confirm it before training", "Учебные данные загружены. Проверьте столбцы и сохраните набор."));
                }}>{ui("Load synthetic practice CSV (80 rows)", "Загрузить учебные данные (80 строк)")}</Button>
                <p className="property-description">{ui("This replaces only the unsaved CSV editor draft. Confirming it creates a normal persisted DatasetContract; it never starts training or opens the final test.", "Заменяется только черновик CSV.")}</p>
              </div>}
              <details className="csv-editor" open={!pendingDatasetFile}><summary>{ui("CSV editor", "Редактор CSV")}</summary>
              <label className="field-label">
                {ui("CSV data", "Данные CSV")}
                <textarea
                  aria-label={ui("CSV data", "Данные CSV")}
                  value={csvText}
                  disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset}
                  onChange={(event) => updateCsvText(event.target.value)}
                  rows={8}
                />
              </label>
              </details>
              <div className="contract-grid mint-schema-fields" id="mint-data-schema" tabIndex={-1}>
                <h3>{ui("Dataset schema", "Схема данных")}</h3>
                <label className="field-label">
                  {ui("Target", "Целевой столбец")}
                  {pendingDatasetProfile ? (
                    <select aria-label={ui("Target", "Целевой столбец")} disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset} value={target} onChange={(event) => event.target.value ? assignColumnRole(event.target.value, "target") : setTarget("")}>
                      <option value="">{ui("Select target column", "Выберите столбец")}</option>
                      {pendingDatasetProfile.columns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}
                    </select>
                  ) : (
                    <TextInput aria-label={ui("Target", "Целевой столбец")} value={target} onUpdate={setTarget} disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset} />
                  )}
                </label>
                <label className="field-label">
                  {ui("Task", "Задача")}
                  <select
                    aria-label={ui("Task", "Задача")}
                    disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset}
                    value={task}
                    onChange={(event) => setTask(event.target.value)}
                  >
                    <option value="binary_classification">
                      {ui("Binary classification", "Бинарная классификация")}
                    </option>
                    <option value="regression">{ui("Regression", "Регрессия")}</option>
                  </select>
                </label>
                <label className="field-label">
                  {ui("ID columns", "Столбцы ID")}
                  <TextInput aria-label={ui("ID columns", "Столбцы ID")} value={idColumns} onUpdate={setIdColumns} placeholder={profile?.id_candidates.join(", ") || ui("comma-separated, optional", "через запятую, необязательно")} disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset} />
                </label>
                <label className="field-label">
                  {ui("Exclude from model", "Не использовать в модели")}
                  <TextInput aria-label={ui("Excluded feature columns", "Исключённые столбцы")} value={excludedColumns} onUpdate={setExcludedColumns} placeholder={ui("column names, comma-separated", "названия через запятую")} disabled={!datasetStateResolved || importingDatasetFile || confirmingCsvDataset} />
                </label>
              </div>
              <p className="property-description">{ui("Excluded columns remain in the source dataset but are not passed to model fitting. Confirm the exact names before saving the contract.", "Исключённые столбцы сохранятся в исходных данных, но не попадут в модель.")}</p>
              {pendingDatasetProfile && (
                <div className="data-summary" aria-label={ui("Selected file schema preview", "Предпросмотр структуры файла")}>
                  {ui(`Candidate preview · ${pendingDatasetFile?.name} · ${pendingDatasetProfile.row_count} rows · ${pendingDatasetProfile.columns.length} columns · not saved`, `Предпросмотр · ${pendingDatasetFile?.name} · ${pendingDatasetProfile.row_count} строк · ${pendingDatasetProfile.columns.length} столбцов · не сохранено`)}
                  <div className="data-table-wrap"><table className="data-table"><thead><tr><th>{ui("column", "столбец")}</th><th>{ui("proposed role", "предложено")}</th><th>{ui("confirmed role", "выбрано")}</th><th>{ui("type", "тип")}</th></tr></thead><tbody>{pendingDatasetProfile.columns.map((column) => <tr key={column.name} className={columnRole(column.name) === "target" ? "target-row" : undefined}><td>{column.name}</td><td>{uiStatus(column.proposed_role)}</td><td><select aria-label={ui(`Role for ${column.name}`, `Роль столбца ${column.name}`)} value={columnRole(column.name)} disabled={!datasetStateResolved || project.read_only || importingDatasetFile || confirmingCsvDataset} onChange={(event) => assignColumnRole(column.name, event.target.value as "target" | "id" | "excluded" | "feature")}><option value="feature">{ui("Model feature", "Признак модели")}</option><option value="target">{ui("Target", "Цель")}</option><option value="id">ID</option><option value="excluded">{ui("Exclude from model", "Исключить")}</option></select></td><td>{column.semantic_type} · {column.dtype}</td></tr>)}</tbody></table></div>
                </div>
              )}
              {profile && !pendingDatasetFile && (
                <div className="data-summary">
                  {ui(`Rows: ${profile.row_count} · columns: ${profile.columns.length} · ID candidates: ${profile.id_candidates.join(", ") || "none"}`, `Строк: ${profile.row_count} · столбцов: ${profile.columns.length} · возможные ID: ${profile.id_candidates.join(", ") || "нет"}`)}
                  <div className="info-message">{ui("Role proposals are advisory. Select each column's role here or edit the fields above; changes remain a draft until you confirm the DatasetContract.", "Проверьте роли столбцов: предложения автоматические. До сохранения изменения остаются черновиком.")}</div>
                  <div className="data-table-wrap"><table className="data-table"><thead><tr><th>{ui("column", "столбец")}</th><th>{ui("proposal", "предложено")}</th><th>{ui("confirmed role", "выбрано")}</th><th>{ui("confidence", "уверенность")}</th><th>{ui("reason", "основание")}</th></tr></thead><tbody>{profile.columns.map((column) => <tr key={column.name} className={columnRole(column.name) === "target" ? "target-row" : undefined}><td>{column.name}</td><td>{uiStatus(column.proposed_role)}</td><td><select aria-label={ui(`Role for ${column.name}`, `Роль столбца ${column.name}`)} value={columnRole(column.name)} disabled={!datasetStateResolved || project.read_only || importingDatasetFile || confirmingCsvDataset} onChange={(event) => assignColumnRole(column.name, event.target.value as "target" | "id" | "excluded" | "feature")}><option value="feature">{ui("Model feature", "Признак модели")}</option><option value="target">{ui("Target", "Цель")}</option><option value="id">ID</option><option value="excluded">{ui("Exclude from model", "Исключить")}</option></select></td><td>{Math.round(column.role_confidence * 100)}%</td><td><details><summary>{ui("Details","Подробности")}</summary>{column.role_reason}</details></td></tr>)}</tbody></table></div>
                </div>
              )}
              <div className="form-actions">
                <Button view="outlined" disabled={!datasetStateResolved || !!pendingDatasetFile || importingDatasetFile || confirmingCsvDataset} onClick={inspectCsv} data-ruflex-action="dataset.inspect">
                  {ui("Inspect dataset", "Проверить данные")}
                </Button>
                <Button
                  view="action"
                  disabled={!datasetStateResolved || !!pendingDatasetFile || !profile || !target.trim() || project.read_only || confirmingCsvDataset || importingDatasetFile}
                  onClick={confirmCsv}
                  data-ruflex-action="dataset.confirm"
                >
                  {confirmingCsvDataset ? ui("Saving dataset…", "Сохранение…") : ui("Confirm dataset contract", "Сохранить набор данных")}
                </Button>
                {pendingDatasetFile && (
                  <>
                    <span className="property-description" aria-live="polite">{inspectingDatasetFile ? ui(`Inspecting ${pendingDatasetFile.name}…`, `Проверка ${pendingDatasetFile.name}…`) : importingDatasetFile ? ui(`Importing ${pendingDatasetFile.name}…`, `Импорт ${pendingDatasetFile.name}…`) : ui(`Selected: ${pendingDatasetFile.name} · target: ${target || "select from inspected columns"}`, `Выбран ${pendingDatasetFile.name} · цель: ${target || "выберите столбец"}`)}</span>
                    <Button view="action" disabled={!pendingDatasetProfile || !target.trim() || project.read_only || inspectingDatasetFile || importingDatasetFile || confirmingCsvDataset} onClick={importDatasetFile} data-ruflex-action="dataset.import.confirm">
                      {importingDatasetFile ? ui("Saving file…", "Сохранение…") : ui("Confirm target and import file", "Импортировать файл")}
                    </Button>
                  </>
                )}
              </div>
            </div>
            <aside className="data-health">
              <span className="eyebrow">{ui("DATASET HEALTH", "ПРОВЕРКА ДАННЫХ")}</span>
              {dataset ? (
                <>
                  <strong>
                    {dataset.audit.findings.length
                      ? ui(`${dataset.audit.findings.length} findings`, `Замечаний: ${dataset.audit.findings.length}`)
                      : ui("No basic integrity findings", "Проблем не найдено")}
                  </strong>
                  {dataset.audit.findings.map((finding) => (
                    <div
                      key={`${finding.code}-${JSON.stringify(finding.evidence)}`}
                      className="audit-finding"
                    >
                      <span>{finding.code}</span>
                      <small>{finding.remediation}</small>
                    </div>
                  ))}
                </>
              ) : (
                <span>{ui("Inspect and confirm the dataset to create evidence.", "Проверьте и сохраните набор данных.")}</span>
              )}
            </aside>
          </div>
          {dataset && (
            <div className="data-summary">
              {ui("Contract:", "Набор:")} <strong>{dataset.contract.target}</strong> · {dataset.contract.task === "regression" ? ui("regression", "регрессия") : dataset.contract.task === "binary_classification" ? ui("binary_classification", "бинарная классификация") : dataset.contract.task} · {datasetState && <>{datasetState.profile.row_count} {ui("rows", "строк")} · </>}{dataset.contract.feature_columns.length} {ui("features", "признаков")} · {dataset.contract.source_format.toUpperCase()}
              <details><summary>{ui("Dataset identity", "Сведения о файле")}</summary><small>{ui("Row identity:", "Идентификатор строки:")} {dataset.contract.row_identity_scheme}</small><br/><small>{ui("Source:", "Источник:")} {dataset.contract.source_format.toUpperCase()} · SHA-256: <code>{dataset.contract.source_artifact_sha256}</code></small></details>
              {(dataset.contract.source_artifact_sha256 === SYNTHETIC_PRACTICE_SHA256 || learningDatasetForHash(dataset.contract.source_artifact_sha256)) && <p className="scientific-note" data-testid="synthetic-practice-provenance">{ui("Source: RuFLEX synthetic practice fixture.", "Источник: синтетический учебный набор RuFLEX.")}</p>}
              <details aria-label={ui("Frozen dataset roles", "Зафиксированные роли столбцов")}>
                <summary>{ui(`Confirmed roles · ${dataset.contract.feature_columns.length} model features · ${dataset.contract.id_columns.length} IDs · ${dataset.contract.excluded_columns.length} other columns excluded`, `Роли столбцов · признаков: ${dataset.contract.feature_columns.length} · ID: ${dataset.contract.id_columns.length} · исключено: ${dataset.contract.excluded_columns.length}`)}</summary>
                <p><strong>{ui("Model features:", "Признаки модели:")}</strong> {dataset.contract.feature_columns.join(", ") || ui("none", "нет")}</p>
                <p><strong>{ui("ID columns:", "Столбцы ID:")}</strong> {dataset.contract.id_columns.join(", ") || ui("none", "нет")}</p>
                <p><strong>{ui("Excluded from model:", "Исключено из модели:")}</strong> {dataset.contract.excluded_columns.join(", ") || ui("none", "нет")}</p>
              </details>
            </div>
          )}
          {dataset && datasetStateResolved && <TrainDatasetStatistics key={`${project.session_id}:${dataset.contract.dataset_fingerprint}`} sessionId={project.session_id} contract={dataset.contract} runs={trainingRuns} runListStatus={trainingRunsStatus} runListError={trainingRunsError} onRetryRuns={() => setTrainingRunsReload(n=>n+1)} />}
          {dataset && (
            <section className="mint-surface mint-scope" id="mint-data-scope" tabIndex={-1}>
              <h2>{ui("What counts as new?", "Что считать новыми данными?")}</h2>
              {generalizationHydrationStatus === "loading" && <p role="status" data-testid="generalization-loading">{ui("Checking the saved GeneralizationContract… Scope-dependent review is paused until this read completes.", "Проверка сохранённой области применения…")}</p>}
              {generalizationHydrationStatus === "none" && <p className="property-description" data-testid="generalization-empty">{ui("No saved GeneralizationContract exists for this project yet.","Область применения не задана.")}</p>}
              {generalizationHydrationStatus === "error" && <div className="error" role="alert" data-testid="generalization-hydration-error"><strong>{ui("Saved GeneralizationContract could not be verified. Scope-dependent review is paused.", "Не удалось проверить область применения. Связанные проверки приостановлены.")}</strong><p>{generalizationHydrationError}</p><Button view="outlined" onClick={() => setGeneralizationHydrationReload((current) => current + 1)}>{ui("Retry GeneralizationContract", "Повторить проверку области применения")}</Button></div>}
              <div className="contract-grid">
                <label className="field-label">
                  {ui("Intended use", "Назначение")}
                  <TextInput
                    aria-label={ui("Intended use", "Назначение")}
                    value={intendedUse}
                    disabled={generalizationMutationOperation !== null}
                    onUpdate={setIntendedUse}
                  />
                </label>
                <label className="field-label">
                  {ui("Novelty axis", "Ось новизны")}
                  <select
                    aria-label={ui("Novelty axis", "Ось новизны")}
                    value={noveltyAxis}
                    disabled={generalizationMutationOperation !== null}
                    onChange={(event) => setNoveltyAxis(event.target.value)}
                  >
                    <option value="entity">{ui("Entity", "Объект")}</option>
                    <option value="time">{ui("Time", "Время")}</option>
                    <option value="site">{ui("Site", "Площадка")}</option>
                    <option value="device">{ui("Device", "Устройство")}</option>
                    <option value="regime">{ui("Regime", "Режим")}</option>
                  </select>
                </label>
                <label className="field-label">
                  {ui("Scope field", "Поле области применения")}
                  <select
                    aria-label={ui("Generalization scope field", "Поле области применения")}
                    value={scopeField || datasetState?.contract.id_columns[0] || datasetState?.contract.feature_columns[0] || ""}
                    disabled={generalizationMutationOperation !== null}
                    onChange={(event) => setScopeField(event.target.value)}
                  >
                    {datasetState?.profile.columns.map((column) => (
                      <option value={column.name} key={column.name}>{column.name}</option>
                    ))}
                  </select>
                </label>
                <label className="field-label">
                  {ui("Candidate value to classify","Проверяемое значение")}
                  <TextInput
                    aria-label={ui("Generalization candidate value", "Проверяемое значение")}
                    value={scopeCandidateValue}
                    disabled={generalizationMutationOperation !== null}
                    onUpdate={setScopeCandidateValue}
                    placeholder="north or external-lab"
                  />
                </label>
                <label className="field-label">
                  {ui("Supported values","Допустимые значения")}
                  <TextInput
                    aria-label={ui("Supported scope values", "Допустимые значения")}
                    value={supportedScopeValues}
                    disabled={generalizationMutationOperation !== null}
                    onUpdate={setSupportedScopeValues}
                    placeholder="north, south"
                  />
                </label>
                <label className="field-label">
                  {ui("Forbidden values","Запрещённые значения")}
                  <TextInput
                    aria-label={ui("Forbidden scope values", "Запрещённые значения")}
                    value={forbiddenScopeValues}
                    disabled={generalizationMutationOperation !== null}
                    onUpdate={setForbiddenScopeValues}
                    placeholder="external-lab"
                  />
                </label>
                <label className="field-label">
                  {ui("Outside declared supported scope", "Вне заявленной области применения")}
                  <select
                    aria-label={ui("Unsupported scope action", "Действие вне области применения")}
                    value={unsupportedAction}
                    disabled={generalizationMutationOperation !== null}
                    onChange={(event) => setUnsupportedAction(event.target.value as "BLOCK" | "REVIEW")}
                  >
                    <option value="BLOCK">{ui("Block", "Блокировать")}</option>
                    <option value="REVIEW">{ui("Require review", "Передать на проверку")}</option>
                  </select>
                </label>
              </div>
              <div className="form-actions">
                <Button
                  view="outlined"
                  disabled={project.read_only || generalizationHydrationStatus === "loading" || generalizationHydrationStatus === "error" || generalizationMutationOperation !== null || confirmingCsvDataset || importingDatasetFile}
                  onClick={createGeneralization}
                  data-ruflex-action="generalization.declare"
                >
                  {generalizationMutationOperation === "declare" ? ui("Declaring…","Сохранение…") : ui("Declare generalization contract","Сохранить область применения")}
                </Button>
                <Button
                  view="action"
                  disabled={
                    project.read_only ||
                    generalizationMutationOperation !== null ||
                    confirmingCsvDataset ||
                    importingDatasetFile ||
                    generalizationHydrationStatus !== "available" ||
                    !generalization?.lint.can_freeze ||
                    !!generalization.contract.frozen_at
                  }
                  onClick={freezeGeneralization}
                  data-ruflex-action="generalization.freeze"
                >
                  {generalizationMutationOperation === "freeze" ? ui("Freezing…","Фиксация…") : ui("Freeze evaluation contract","Зафиксировать область применения")}
                </Button>
              </div>
              {generalization && (
                <div className="generalization-contract-card">
                  <div className="artifact-details">{ui("Split recommendation:", "Рекомендуемое разбиение:")}{" "}
                    {generalization.recommendations
                      .map((item) => item.family)
                      .join(", ")}{" "}
                    ·{" "}
                    {generalization.contract.frozen_at
                      ? "Frozen"
                      : generalization.lint.can_freeze
                        ? "Ready to freeze"
                        : generalization.lint.findings
                            .map((item) => item.code)
                            .join(", ")}
                  </div>
                  <div className="generalization-scope-grid">
                    <div>
                      <span className="eyebrow">{ui("SUPPORTED SCOPE", "Область применения")}</span>
                      {generalization.contract.supported_scope.length
                        ? generalization.contract.supported_scope.map((rule, index) => <p key={`supported-${index}`}><code>{rule.field} {rule.operator} {JSON.stringify(rule.value)}</code><br /><small>{rule.rationale}</small></p>)
                        : <p><StatusBadge tone="warning">{ui("not explicitly bounded", "Границы не заданы")}</StatusBadge> <small>{ui("No supported-scope rule was declared; this contract must not be read as evidence of unrestricted generalization.", "Допустимая область не задана. Это не подтверждает обобщение без ограничений.")}</small></p>}
                    </div>
                    <div>
                      <span className="eyebrow">{ui("FORBIDDEN / OUTSIDE SCOPE", "Вне области применения")}</span>
                      {generalization.contract.forbidden_scope.length
                        ? generalization.contract.forbidden_scope.map((rule, index) => <p key={`forbidden-${index}`}><code>{rule.field} {rule.operator} {JSON.stringify(rule.value)}</code><br /><small>{rule.rationale}</small></p>)
                        : <p><small>{ui("No explicit forbidden-value rule.", "Явных запретов нет.")}</small></p>}
                      <p><strong>{ui("Outside supported scope: ", "Вне области применения: ")}{generalization.contract.unsupported_action}</strong></p>
                    </div>
                  </div>
                  <div className="form-actions">
                    <Button view="outlined" disabled={generalizationHydrationStatus !== "available" || !datasetState?.preview.length} onClick={() => checkScope("preview")}>{ui("Check first preview row", "Проверить первую строку")}</Button>
                    <Button view="outlined" disabled={generalizationHydrationStatus !== "available" || !datasetState?.preview.length || !scopeCandidateValue.trim()} onClick={() => checkScope("candidate")}>{ui("Check candidate scope", "Проверить значение")}</Button>
                    {scopeClassification && <StatusBadge tone={scopeClassification.disposition === "ALLOW" ? "success" : scopeClassification.disposition === "BLOCK" ? "danger" : "warning"}>{scopeClassification.disposition}</StatusBadge>}
                  </div>
                  {scopeClassification && <p className="property-description">{scopeClassification.reasons.join(" ")}</p>}
                </div>
              )}
            </section>
          )}
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
        </section>
      ) : active === "MODELS" ? (
        <>
        <WorkspaceSectionNav items={[{id: "mint-model-catalog", label: ui("Catalog", "Каталог")}, {id: "mint-fis-editor", label: ui("FIS editor", "Редактор FIS")}]}/>
        <section className="feature-workspace model-route-guide" id="mint-model-catalog" tabIndex={-1} data-testid="model-route-guide">
          <div className="choice-heading"><WorkbenchMark kind="anfis"/><div><strong>{ui("Trainable models", "Обучаемые модели")}</strong><p>{ui("Choose logistic or linear regression, trees, ensembles, MLP, or a neuro-fuzzy model in Training. This section below edits a separate rule-based FIS.", "ANFIS, регрессия, деревья и MLP. Ниже — редактор нечётких правил FIS.")}</p></div></div>
          {datasetStateStatus === "available" && datasetState ? (
            <Button view="action" onClick={() => { setResearchOpen(false); setActive("STUDIES"); }} data-ruflex-action="models.open-training">{ui("Choose a model to train", "Выбрать модель для обучения")}</Button>
          ) : datasetStateStatus === "none" ? (
            <Button view="action" onClick={() => setActive("DATA")} data-ruflex-action="models.open-data">{ui("Save data first", "Сначала сохранить данные")}</Button>
          ) : <p role="status">{datasetStateStatus === "error" ? ui("Dataset state could not be verified. Open Data and retry before creating a model.", "Не удалось проверить данные. Откройте «Данные» и повторите проверку.") : ui("Checking saved data…", "Проверка сохранённых данных…")}</p>}
        </section>
        <ModelCatalog/>
        <section id="mint-fis-editor" tabIndex={-1} className="mint-fis-editor"><BuildWorkspace
          project={project}
          dataset={datasetState}
          evaluation={fisEvaluation}
          evaluationStatus={fisEvaluationStatus}
          evaluationError={fisEvaluationError}
          onRetryEvaluation={() => setFisEvaluationReload((current) => current + 1)}
          theme={theme}
          fis={fis}
          modelContextStatus={overviewContextSessionId === project.session_id ? overviewContextStatus : "loading"}
          modelContextError={overviewContextError}
          onRetryModelContext={() => setOverviewContextReload((current) => current + 1)}
          sourceExplanationId={explanation?.explanation_id ?? null}
          selectedExpertCorrectionId={selectedExpertCorrectionId}
          onExpertCorrection={bindProjectSession(project.session_id, setExpertCorrection)}
          onFisChange={bindProjectSession(project.session_id, setFis)}
          onEvaluation={bindProjectSession(project.session_id, (evaluation) => {
            setPreviousFisEvaluation(fisEvaluation);
            setFisEvaluation(evaluation);
            setFisEvaluationStatus("available");
            setFisEvaluationError(null);
            void refreshArtifactInventory(project.session_id);
          })}
          onOpenTrace={() => setActive("EVIDENCE")}
        /></section>
        </>
      ) : active === "STUDIES" ? (
        <>
        <div className="research-entry"><div className="choice-heading"><WorkbenchMark kind="research"/><div><strong>{ui("Comparative experiment", "Сравнение моделей")}</strong><p>{ui("Models on one fixed split", "Единое разбиение данных")}</p></div></div><Button view="outlined" data-ruflex-action="research.open" data-testid="research-open" onClick={() => setResearchOpen(!researchOpen)}>{researchOpen ? ui("Single model / studies", "Отдельные модели / серии") : ui("Research Studio", "Research Studio · Исследование")}</Button></div>
        {researchOpen ? <ResearchStudio key={project.session_id} project={project} dataset={datasetState} theme={theme} onOpenData={() => setActive("DATA")} /> : <ExperimentWorkspace
          key={project.session_id}
          project={project}
          dataset={datasetState}
          datasetHydrationStatus={datasetStateStatus}
          datasetHydrationError={datasetStateError}
          onRetryDatasetHydration={() => setDatasetStateReload((current) => current + 1)}
          run={trainingRun}
          study={trainingStudy}
          studyHydrationStatus={trainingStudyStatus}
          studyHydrationError={trainingStudyError}
          onRetryStudyHydration={() => setTrainingStudyReload((current) => current + 1)}
          finalTestState={finalTestEvidenceStatus === "none" || finalTestEvidenceStatus === "available" ? finalTestEvaluation && datasetState && finalTestEvaluation.dataset_fingerprint === datasetState.contract.dataset_fingerprint ? "opened" : "closed" : finalTestEvidenceStatus === "error" ? "error" : "loading"}
          onRetryFinalTestState={() => setFinalTestEvidenceReload((current) => current + 1)}
          onOpenData={() => setActive("DATA")}
          onOpenAnalysis={() => setActive("ANALYSES")}
          onOpenExplanation={() => setActive("EVIDENCE")}
          theme={theme}
          onRun={bindProjectSession(project.session_id, (run) => {
            setTrainingRun(run);
            setTrainingRunsReload((current) => current + 1);
            setStatus(ui(`Training run ${run.run_id.slice(0, 8)} completed`, "Обучение завершено. Результат сохранён."));
            void refreshArtifactInventory(project.session_id);
          })}
          onStudy={bindProjectSession(project.session_id, (study) => { setTrainingStudy(study); setTrainingStudyStatus("available"); setTrainingStudyError(null); })}
          onStabilityAnalysisChange={bindProjectSession(project.session_id, handleStabilityAnalysisChange)}
          onStabilityGatePolicyChange={bindProjectSession(project.session_id, setStabilityGatePolicy)}
        />}
        </>
      ) : active === "ANALYSES" ? (
        <>
        <WorkspaceSectionNav items={[{id: "mint-validation", label: ui("Validation", "Валидация")}, ...(trainingRun ? [{id: "mint-final-test", label: ui("Final TEST", "Финальный тест")}] : []), {id: "mint-external", label: ui("External prediction", "Внешний прогноз")}]}/>
        <EvaluationWorkspace key={project.session_id} project={project} dataset={datasetState} datasetHydrationStatus={datasetStateStatus} datasetHydrationError={datasetStateError} onRetryDatasetHydration={() => setDatasetStateReload((current) => current + 1)} fis={fis} modelContextStatus={overviewContextSessionId === project.session_id ? overviewContextStatus : "loading"} modelContextError={overviewContextError} onRetryModelContext={() => setOverviewContextReload((current) => current + 1)} run={trainingRun} runs={trainingRuns} runListStatus={trainingRunsStatus} runListError={trainingRunsError} onRetryRunList={() => setTrainingRunsReload((current) => current + 1)} study={trainingStudy} evaluation={analysisEvaluation} evaluationStatus={analysisEvaluationStatus} evaluationError={analysisEvaluationError} onRetryEvaluation={() => setAnalysisEvaluationReload((current) => current + 1)} validationPolicyEvidenceStatus={validationPolicyEvidenceStatus} validationPolicyEvidenceError={validationPolicyEvidenceError} onRetryValidationPolicyEvidence={() => setValidationPolicyEvidenceReload((current) => current + 1)} calibrationTransform={calibrationTransform} decisionThreshold={decisionThreshold} finalTestEvaluation={finalTestEvaluation} finalTestEvidenceStatus={finalTestEvidenceStatus} finalTestEvidenceError={finalTestEvidenceError} onRetryFinalTestEvidence={() => setFinalTestEvidenceReload((current) => current + 1)} comparison={analysisComparison} comparisonHydrationStatus={analysisComparisonHydrationStatus} comparisonHydrationError={analysisComparisonHydrationError} onRetryComparison={() => setAnalysisComparisonHydrationReload((current) => current + 1)} sliceAnalysis={sliceAnalysis} sliceAnalysisHydrationStatus={sliceAnalysisHydrationStatus} sliceAnalysisHydrationError={sliceAnalysisHydrationError} onRetrySliceAnalysis={() => setSliceAnalysisHydrationReload((current) => current + 1)} selectivePolicy={selectivePolicy} stabilityGatePolicy={stabilityGatePolicy} theme={theme} onEvaluation={bindProjectSession(project.session_id, (evaluation) => { setAnalysisEvaluation(evaluation); setAnalysisEvaluationStatus("available"); })} onCalibration={bindProjectSession(project.session_id, setCalibrationTransform)} onThreshold={bindProjectSession(project.session_id, setDecisionThreshold)} onSelectivePolicy={bindProjectSession(project.session_id, setSelectivePolicy)} onFinalTest={bindProjectSession(project.session_id, (evaluation) => { setFinalTestEvaluation(evaluation); if (evaluation) setFinalTestEvidenceStatus("available"); })} onSelectSuggestedRun={async (runId) => { const sessionId = project.session_id; if (!trainingRuns.some((candidate) => candidate.run_id === runId)) throw new Error("Suggested run is not in the verified saved run list."); const selected = await studioApi.getTrainingRun(sessionId, runId); if (projectSessionRef.current !== sessionId || selected.run_id !== runId) throw new Error("Project or suggested run identity changed while reopening."); setTrainingRun(selected); setStatus(`Inspecting validation candidate ${selected.model_kind} · ${runId.slice(0, 8)}`); }} onComparison={bindProjectSession(project.session_id, (comparison) => { setAnalysisComparison(comparison); setAnalysisComparisonHydrationStatus("available"); setAnalysisComparisonHydrationError(null); })} onSliceAnalysis={bindProjectSession(project.session_id, (analysis) => { setSliceAnalysis(analysis); setSliceAnalysisHydrationStatus("available"); setSliceAnalysisHydrationError(null); })} />
        <ExternalPredictionWorkspace key={`external-${project.session_id}`} project={project} theme={theme} runs={trainingRuns} runListStatus={trainingRunsStatus} runListError={trainingRunsError} onRetryRunList={() => setTrainingRunsReload((current) => current+1)} onSaved={() => { void refreshArtifactInventory(project.session_id); }} />
        </>
      ) : active === "EVIDENCE" ? (
        <EvidenceWorkspace
          onOpenResearch={() => { setActive("STUDIES"); setResearchOpen(true); }}
          project={project}
          dataset={datasetState}
          fis={fis}
          modelContextStatus={overviewContextSessionId === project.session_id ? overviewContextStatus : "loading"}
          modelContextError={overviewContextError}
          onRetryModelContext={() => setOverviewContextReload((current) => current + 1)}
          run={trainingRun}
          evaluation={fisEvaluation}
          previousEvaluation={previousFisEvaluation}
          treeEvidence={treeEvidence}
          treeEvidenceHydrationStatus={treeEvidenceHydrationStatus}
          treeEvidenceHydrationError={treeEvidenceHydrationError}
          onRetryTreeEvidence={() => setTreeEvidenceHydrationReload((current) => current + 1)}
          explanation={explanation}
          explanationHydrationStatus={explanationHydrationStatus}
          explanationHydrationError={explanationHydrationError}
          onRetryExplanation={() => setExplanationHydrationReload((current) => current + 1)}
          explanationCheck={explanationCheck}
          explanationCheckHydrationStatus={explanationCheckHydrationStatus}
          explanationCheckHydrationError={explanationCheckHydrationError}
          onRetryExplanationCheck={() => setExplanationCheckHydrationReload((current) => current + 1)}
          behaviorResult={behaviorResult}
          behaviorSpec={behaviorSpec}
          behaviorSpecResultStatus={behaviorSpecResultStatus}
          behaviorSpecResultError={behaviorSpecResultError}
          onRetryBehaviorSpecResult={() => setBehaviorSpecResultReload((current) => current + 1)}
          lineageBehaviorComparison={lineageBehaviorComparison}
          reproducibility={reproducibility}
          reproducibilityHydrationStatus={reproducibilityHydrationStatus}
          reproducibilityHydrationError={reproducibilityHydrationError}
          onRetryReproducibility={() => setReproducibilityHydrationReload((current) => current + 1)}
          exhaustive={exhaustive}
          exhaustiveHydrationStatus={exhaustiveHydrationStatus}
          exhaustiveHydrationError={exhaustiveHydrationError}
          onRetryExhaustive={() => setExhaustiveHydrationReload((current) => current + 1)}
          assurance={assurance}
          verificationBundleRecord={verificationBundleRecord}
          assuranceHydrationStatus={assuranceHydrationStatus}
          assuranceHydrationError={assuranceHydrationError}
          onRetryAssurance={() => setAssuranceHydrationReload((current) => current + 1)}
          selectivePolicy={selectivePolicy}
          generalization={generalization}
          generalizationHydrationStatus={generalizationHydrationStatus}
          generalizationHydrationError={generalizationHydrationError}
          onRetryGeneralization={() => setGeneralizationHydrationReload((current) => current + 1)}
          theme={theme}
          onExplanation={bindProjectSession(project.session_id, (value) => {
            setExplanation(value);
            setExplanationHydrationStatus(value ? "available" : "none");
            setExplanationHydrationError(null);
          })}
          onExplanationCheck={bindProjectSession(project.session_id, (value) => {
            setExplanationCheck(value);
            setExplanationCheckHydrationStatus(value ? "available" : "none");
            setExplanationCheckHydrationError(null);
          })}
          onBehaviorResult={bindProjectSession(project.session_id, (result) => {
            setBehaviorResult(result);
            setBehaviorSpecResultStatus(result ? "available" : "none");
            setBehaviorSpecResultError(null);
          })}
          onReproducibility={bindProjectSession(project.session_id, (value) => {
            setReproducibility(value);
            setReproducibilityHydrationStatus(value ? "available" : "none");
            setReproducibilityHydrationError(null);
          })}
          onExhaustive={bindProjectSession(project.session_id, (value) => {
            setExhaustive(value);
            setExhaustiveHydrationStatus(value ? "available" : "none");
            setExhaustiveHydrationError(null);
          })}
          onAssurance={bindProjectSession(project.session_id, (value) => {
            setAssurance(value);
            setAssuranceHydrationStatus(value ? "available" : "none");
            setAssuranceHydrationError(null);
          })}
        />
      ) : active === "HISTORY" ? (
        <section className="feature-workspace mint-history">
          <p className="property-description">{ui("Saved project objects and previous results. Open an object to inspect its actual persisted state.", "Сохранённые объекты и предыдущие результаты. Откройте объект, чтобы изучить его сохранённое состояние.")}</p>
          <ProjectLineage graph={overviewContextSessionId === project.session_id ? lineage : null} status={overviewContextSessionId === project.session_id ? lineageStatus : "loading"} error={lineageError} objectError={lineageObjectError} onRetryObject={() => { if (lineageRetryNode) void openLineageNode(lineageRetryNode); }} onRetry={() => setLineageReload((current) => current + 1)} onOpen={openLineageNode} historyMode/>
        </section>
      ) : (
        <section className="foundation-workspace">
          <section className="mint-hero mint-project-hero"><div><span className="eyebrow">{ui("Project overview", "Обзор проекта")}</span><h1>{project.name}</h1><p>{lineageStatus === "loaded" && lineage ? `${lineage.nodes.length} ${ui("saved objects", "сохранённых объектов")}` : ui("Saved data, models and results", "Данные, модели и результаты")}</p></div><RibbonArtwork/></section>
          {overviewContextStatus === "loading" && <div role="status">{ui("Checking saved model and training context before showing project next steps…", "Проверка сохранённых моделей…")}</div>}
          {overviewContextStatus === "error" && <div className="error" role="alert"><strong>{ui("Could not verify saved model or training context.", "Не удалось проверить сохранённые модели.")}</strong><p>{overviewContextError ?? ui("The project is not assumed to be empty after a failed read.", "Состояние проекта неизвестно.")}</p><Button view="outlined" onClick={() => setOverviewContextReload((current) => current + 1)}>{ui("Retry project context check", "Повторить проверку")}</Button></div>}
          {integrityStatus === "error" && <div className="error" role="alert"><strong>{ui("Project integrity is unavailable.", "Проверка целостности недоступна.")}</strong><p>{integrityError ?? ui("Persisted project evidence has not been verified.", "Сохранённые объекты не проверены.")}</p><Button view="outlined" onClick={() => setIntegrityReload((current) => current + 1)}>{ui("Retry integrity check", "Повторить проверку")}</Button></div>}
          {integrityStatus === "available" && integrity && integrity.status !== "PASS" && <div className="trace-card project-integrity-summary" data-testid="project-integrity" role="alert"><div className="evidence-check-header"><strong>{ui("Project needs attention", "Проверьте целостность проекта")}</strong><StatusBadge tone={integrity.status === "FAIL" ? "danger" : "warning"}>{uiStatus(integrity.status)}</StatusBadge></div><p>{ui(`${integrity.issues.length} issue(s) need review.`, `Проблем: ${integrity.issues.length}.`)}</p><details open><summary>{ui("Inspection details", "Подробности")}</summary><p>{integrity.scientific_note}</p>{integrity.issues.map((issue) => <p className="property-description" key={`${issue.code}-${issue.path}`}>{issue.code} · {issue.path} · {issue.detail}</p>)}</details></div>}
          {overviewContextStatus === "loaded" && datasetStateStatus === "none" && !fis && !trainingRun && (
            <section className="quick-start-card" aria-label={ui("Optional quick start", "Начало работы")}>
              <div>
                <h2>{ui("Start with your data", "Добавьте данные")}</h2>
                <p>{ui("Import a CSV or Excel file and choose the target column.", "Загрузите CSV или Excel и укажите целевой столбец.")}</p>
              </div>
              <Button view="action" onClick={() => setActive("DATA")} data-ruflex-action="project.quickstart.data">{ui("Review or import data", "Открыть данные")}</Button>
            </section>
          )}
          {overviewContextStatus === "loaded" && datasetStateStatus === "available" && datasetState && !trainingRun && (
            <section className="quick-start-card" aria-label={ui("Optional next step", "Следующий шаг")}>
              {projectStudyNextStep({ status: trainingStudyStatus, hasStudy: Boolean(trainingStudy), hasTrainingRun: Boolean(trainingRun) }) === "TRAIN" && <>
              <div>
                <h2>{ui("Your dataset is ready for a model fit", "Данные готовы к обучению")}</h2>

              </div>
              <Button view="action" onClick={() => { setResearchOpen(false); setActive("STUDIES"); }} data-ruflex-action="project.quickstart.training">{ui("Open Training", "Открыть обучение")}</Button>
              </>}
              {projectStudyNextStep({ status: trainingStudyStatus, hasStudy: Boolean(trainingStudy), hasTrainingRun: Boolean(trainingRun) }) === "OPEN_SAVED_STUDY" && <>
                <div>
                  <h2>{ui("Your TrainingStudy is ready to inspect", "Эксперимент готов к просмотру")}</h2>
                  <p>{ui(`${trainingStudy?.name} · ${trainingStudy?.seed_runs.length} persisted runs. Open the study to review its selected run and validation evidence; no new fit is started.`, `${trainingStudy?.name} · ${trainingStudy?.seed_runs.length} запусков. Новое обучение не начнётся.`)}</p>
                </div>
                <Button view="action" onClick={() => { setResearchOpen(false); setActive("STUDIES"); }} data-ruflex-action="project.quickstart.study">{ui("Open saved study", "Открыть эксперимент")}</Button>
              </>}
              {projectStudyNextStep({ status: trainingStudyStatus, hasStudy: Boolean(trainingStudy), hasTrainingRun: Boolean(trainingRun) }) === "CHECKING" && <p role="status">{ui("Checking saved study history before suggesting a next step…", "Проверка истории обучения…")}</p>}
              {projectStudyNextStep({ status: trainingStudyStatus, hasStudy: Boolean(trainingStudy), hasTrainingRun: Boolean(trainingRun) }) === "UNAVAILABLE" && <div role="alert"><strong>{ui("Saved study history could not be verified, so no training next step is suggested.", "Историю обучения проверить не удалось.")}</strong><p>{trainingStudyError}</p><Button view="outlined" onClick={() => setTrainingStudyReload((current) => current + 1)}>{ui("Retry study history", "Повторить проверку")}</Button></div>}
            </section>
          )}
          {overviewContextStatus === "loaded" && trainingRun && <section className="quick-start-card" aria-label={ui("Continue work", "Продолжить работу")}>
            <div>
              <h2>{analysisEvaluation ? ui("Review saved validation results", "Просмотрите результаты валидации") : ui("Evaluate the trained model", "Оцените обученную модель")}</h2>

            </div>
            <Button view="action" onClick={() => setActive("ANALYSES")}>{ui("Open Analysis", "Открыть анализ")}</Button>
          </section>}
          <section className="mint-workflow" aria-label={ui("Project workflow", "Рабочий процесс проекта")}>
            <h2>{ui("Workflow", "Рабочий процесс")}</h2>
            <div className="mint-workflow-grid">{([ ["DATA", "data", "Source and roles", "Источник и роли"], ["MODELS", "anfis", "Model and FIS", "Модель и FIS"], ["STUDIES", "stability", "Settings and runs", "Параметры и запуски"], ["ANALYSES", "research", "Validation and results", "Валидация и результаты"] ] as const).map(([section, mark, en, ru]) => <button key={section} type="button" className="mint-stage" aria-label={ui(`Go to ${WORKBENCH_TITLES_EN[section]}`, `Перейти в раздел «${WORKBENCH_TITLES_RU[section]}»`)} onClick={() => { if (section === "STUDIES") setResearchOpen(false); setActive(section); }}><WorkbenchMark kind={mark}/><span aria-hidden="true" className="mint-stage-arrow">→</span><strong>{ui(WORKBENCH_TITLES_EN[section], WORKBENCH_TITLES_RU[section])}</strong><small>{ui(en, ru)}</small></button>)}</div>
          </section>
          <div className="mint-project-overview-grid">
          <div className="mint-project-main">
          {(lineageStatus === "error" || (lineageStatus === "loaded" && lineage?.nodes.some((node) => node.target !== "PROJECT"))) && <div className="project-lineage-panel">
            <div>

              <h3>{ui("Persisted provenance graph", "Данные, модели и результаты")}</h3>

            </div>
            <ProjectLineage
              graph={lineage}
              status={lineageStatus}
              error={lineageError}
              objectError={lineageObjectError}
              onRetryObject={() => { if (lineageRetryNode) void openLineageNode(lineageRetryNode); }}
              onRetry={() => setLineageReload((current) => current + 1)}
              onOpen={openLineageNode}
            />
          </div>}
          </div><aside className="mint-surface mint-project-facts"><h2>{ui("About the project", "О проекте")}</h2><dl className="compact-definition"><dt>{ui("Name", "Название")}</dt><dd>{project.name}</dd><dt>{ui("Access", "Режим")}</dt><dd>{project.read_only ? ui("Read only", "Только чтение") : ui("Read/write", "Чтение и запись")}</dd>{datasetStateStatus === "available" && datasetState && <><dt>{ui("Task", "Задача")}</dt><dd>{datasetState.contract.task === "regression" ? ui("Regression", "Регрессия") : datasetState.contract.task === "binary_classification" ? ui("Binary classification", "Бинарная классификация") : datasetState.contract.task}</dd></>}{lineageStatus === "loaded" && lineage && <><dt>{ui("Saved objects", "Сохранённые объекты")}</dt><dd>{lineage.nodes.length}</dd></>}</dl>{project.description && <p>{project.description}</p>}<details><summary>{ui("Project information", "Сведения о проекте")}</summary><p>{project.root}</p><code>{project.project_id}</code></details><Button view="outlined" onClick={() => { setResearchOpen(false); setActive("HISTORY"); }}>{ui("Open saved history", "Открыть историю проекта")}</Button></aside></div>
        </section>
      )}
    </AppShell>
  );
}
