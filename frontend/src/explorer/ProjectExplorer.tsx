import {
  AnalysisEvaluation,
  AnalysisComparison,
  CalibrationTransform,
  DecisionThresholdPolicy,
  FinalTestEvaluation,
  ExplanationCheck,
  ExplanationContract,
  BehaviorSpecResult,
  ExplanationReproducibilityAnalysis,
  ExhaustiveLabResult,
  AssuranceCase,
  ExpertCorrectionRevision,
  ArtifactRecord,
  DatasetState,
  FISEvaluation,
  FISSpec,
  GeneralizationResponse,
  SliceAnalysis,
  TrainingRun,
  LineageGraph,
  TrainingStudy,
  StudyStabilityAnalysis,
  StabilityGatePolicy,
  TreePathEvidence,
} from "../api";
import { ui, uiLanguage, uiStatus } from "../design/language";
import { savedAnalysisHistory } from "./analysisHistory";

type ObjectTarget = "DATA" | "MODELS" | "STUDIES" | "ANALYSES" | "EVIDENCE";

export function assuranceGateSummary(assurance: AssuranceCase): string {
  const counts = assurance.gates.reduce(
    (summary, gate) => {
      summary[gate.status] += 1;
      return summary;
    },
    { PASS: 0, WARN: 0, FAIL: 0, NOT_AVAILABLE: 0 },
  );
  return ui(`${counts.PASS} passed · ${counts.WARN} warnings · ${counts.FAIL} failed · ${counts.NOT_AVAILABLE} unavailable`, `${counts.PASS} пройдено · ${counts.WARN} предупреждений · ${counts.FAIL} ошибок · ${counts.NOT_AVAILABLE} недоступно`);
}

export function ProjectExplorer({
  projectName,
  emptyProjectVerified = false,
  dataset,
  fis,
  trainingRun,
  trainingStudy,
  stabilityAnalysis,
  stabilityAnalysisHydrationStatus = "available",
  stabilityAnalysisHydrationError,
  onRetryStabilityAnalysis,
  stabilityGatePolicy,
  evaluation,
  evaluationStatus = "available",
  evaluationError = null,
  onRetryEvaluation = () => undefined,
  analysisEvaluation,
  analysisComparison,
  calibrationTransform,
  decisionThreshold,
  finalTestEvaluation,
  lineage = null,
  lineageStatus = "idle",
  lineageError = null,
  onRetryLineage,
  trainingRuns = [],
  sliceAnalysis,
  generalization,
  treeEvidence,
  treeEvidenceHydrationStatus = "available",
  treeEvidenceHydrationError,
  onRetryTreeEvidence,
  explanation,
  explanationCheck,
  behaviorResult,
  reproducibility,
  exhaustive,
  assurance,
  expertCorrection,
  artifacts,
  selected,
  onSelect,
}: {
  projectName?: string;
  emptyProjectVerified?: boolean;
  dataset: DatasetState | null;
  fis: FISSpec | null;
  trainingRun: TrainingRun | null;
  trainingStudy: TrainingStudy | null;
  stabilityAnalysis: StudyStabilityAnalysis | null;
  stabilityAnalysisHydrationStatus?: "idle" | "loading" | "none" | "available" | "error";
  stabilityAnalysisHydrationError?: string | null;
  onRetryStabilityAnalysis?: () => void;
  stabilityGatePolicy: StabilityGatePolicy | null;
  evaluation: FISEvaluation | null;
  evaluationStatus?: "idle" | "loading" | "none" | "available" | "error";
  evaluationError?: string | null;
  onRetryEvaluation?: () => void;
  analysisEvaluation: AnalysisEvaluation | null;
  analysisComparison: AnalysisComparison | null;
  calibrationTransform: CalibrationTransform | null;
  decisionThreshold: DecisionThresholdPolicy | null;
  finalTestEvaluation: FinalTestEvaluation | null;
  lineage?: LineageGraph | null;
  lineageStatus?: "idle" | "loading" | "loaded" | "error";
  lineageError?: string | null;
  onRetryLineage?: () => void;
  trainingRuns?: TrainingRun[];
  sliceAnalysis: SliceAnalysis | null;
  generalization: GeneralizationResponse | null;
  treeEvidence: TreePathEvidence | null;
  treeEvidenceHydrationStatus?: "idle" | "loading" | "none" | "available" | "error";
  treeEvidenceHydrationError?: string | null;
  onRetryTreeEvidence?: () => void;
  explanation: ExplanationContract | null;
  explanationCheck: ExplanationCheck | null;
  behaviorResult: BehaviorSpecResult | null;
  reproducibility: ExplanationReproducibilityAnalysis | null;
  exhaustive: ExhaustiveLabResult | null;
  assurance: AssuranceCase | null;
  expertCorrection: ExpertCorrectionRevision | null;
  artifacts: ArtifactRecord[];
  selected: string;
  onSelect: (target: ObjectTarget) => void;
}) {
  const traceCount = artifacts.filter(
    (artifact) =>
      artifact.media_type === "application/vnd.ruflex.fis-trace+json",
  ).length;
  const hasSavedObjects = Boolean(dataset || fis || trainingRun || trainingStudy || stabilityAnalysis || stabilityGatePolicy || evaluation || analysisEvaluation || analysisComparison || calibrationTransform || decisionThreshold || finalTestEvaluation || sliceAnalysis || generalization || treeEvidence || explanation || explanationCheck || behaviorResult || reproducibility || exhaustive || assurance || expertCorrection || traceCount);
  const hasReadError = stabilityAnalysisHydrationStatus === "error" || evaluationStatus === "error" || treeEvidenceHydrationStatus === "error";
  const boundAnalyses = [
    { key: "validation", objectId: analysisEvaluation?.evaluation_id, evidence: analysisEvaluation, label: ui("Validation evaluation", "Оценка на валидации"), detail: analysisEvaluation ? ui(`${Object.keys(analysisEvaluation.metrics).length} metrics`, `${Object.keys(analysisEvaluation.metrics).length} метрик`) : "" },
    { key: "calibration", objectId: calibrationTransform?.calibration_id, evidence: calibrationTransform, label: ui("Calibration transform", "Калибровка"), detail: calibrationTransform ? `${calibrationTransform.method} · ${ui("validation", "валидация")}` : "" },
    { key: "threshold", objectId: decisionThreshold?.threshold_id, evidence: decisionThreshold, label: ui("Decision threshold", "Порог решения"), detail: decisionThreshold ? `${decisionThreshold.selected_threshold.toFixed(2)} · ${decisionThreshold.probability_source}` : "" },
    { key: "final-test", objectId: finalTestEvaluation?.final_test_id, evidence: finalTestEvaluation, label: ui("Final-test evaluation", "Оценка на финальном тесте"), detail: finalTestEvaluation ? ui(`${finalTestEvaluation.test_row_count} rows · frozen policy`, `${finalTestEvaluation.test_row_count} строк · правило зафиксировано`) : "" },
  ].filter((entry) => entry.evidence !== null);
  const belongsToCurrentRun = (entry: typeof boundAnalyses[number]) => Boolean(trainingRun && (
    entry.evidence?.run_id === trainingRun.run_id
    && dataset && trainingRun.dataset_fingerprint === dataset.contract.dataset_fingerprint
  ));
  const visibleAnalyses = boundAnalyses.filter(belongsToCurrentRun);
  const visibleIds = new Set(visibleAnalyses.flatMap(entry => entry.objectId ? [entry.objectId] : []));
  const previousAnalyses = lineageStatus === "loaded" && lineage ? savedAnalysisHistory(lineage, trainingRun ? [...trainingRuns, trainingRun] : trainingRuns, visibleIds) : [];
  const historyLabel = (kind: string) => ({ evaluation: ui("Validation evaluation", "Оценка на валидации"), calibration: ui("Calibration transform", "Калибровка"), decision_threshold: ui("Decision threshold", "Порог решения"), final_test_evaluation: ui("Final-test evaluation", "Оценка на финальном тесте") } as Record<string, string>)[kind] ?? kind;
  const historyDetail = (detail: string | null) => !detail || uiLanguage === "en" ? detail : detail
    .replace("metrics · test locked", "метрик · тест закрыт")
    .replace("validation · n=", "валидация · n=")
    .replace("rows · frozen policy", "строк · правило зафиксировано")
    .replace("raw probability", "исходная вероятность (raw)")
    .replace("calibrated probability", "калиброванная вероятность (calibrated)");
  const item = (target: ObjectTarget, label: string, detail?: string) => (
    <button
      className={
        selected === target ? "object-tree-item selected" : "object-tree-item"
      }
      onClick={() => onSelect(target)}
    >
      <span title={label}>{label}</span>
      {detail && <small>{detail}</small>}
    </button>
  );
  return (
    <div className="project-object-tree">
      {!projectName && (
        <div className="tree-subtitle">{ui("No project open", "Проект не открыт")}</div>
      )}
      {projectName && emptyProjectVerified && !hasSavedObjects && !hasReadError && <p className="tree-empty">{ui("No saved objects yet", "Сохранённых объектов пока нет")}</p>}
      {dataset && <section>
        <strong>{ui("DATA", "Данные")}</strong>
        {item("DATA", dataset.contract.target, ui(`${dataset.profile.row_count} rows`, `${dataset.profile.row_count} строк`))}
      </section>}
      {(dataset || fis || trainingRun || expertCorrection) && <section>
        <strong>{ui("MODELS", "Модели")}</strong>
        {fis ? (
          item("MODELS", fis.name, ui(fis.system_type, fis.system_type === "mamdani" ? "Mamdani" : "Sugeno"))
        ) : dataset ? (
          item("MODELS", ui("New FIS from dataset", "Новая нечёткая модель"), ui("create model", "создать модель"))
        ) : null}
        {trainingRun &&
          item(
            "MODELS",
            ui(`${trainingRun.model_kind === "flat_neuro_fuzzy" ? "ANFIS" : trainingRun.model_kind === "decision_tree" ? "Decision Tree" : trainingRun.model_kind === "random_forest" ? "Random Forest" : trainingRun.model_kind === "gradient_boosting" ? "Gradient Boosting" : trainingRun.model_kind === "logistic_regression" ? "Logistic Regression" : trainingRun.model_kind === "linear_regression" ? "Linear Regression" : trainingRun.model_kind === "mlp" ? "MLP" : trainingRun.model_kind === "deep_fuzzy_feature_learning" ? "Deep Neuro-Fuzzy" : trainingRun.model_kind} ${trainingRun.run_id.slice(0, 8)}`, ({ flat_neuro_fuzzy: "Нейро-нечёткая модель", decision_tree: "Дерево решений", random_forest: "Случайный лес", gradient_boosting: "Градиентный бустинг", logistic_regression: "Логистическая регрессия", linear_regression: "Линейная регрессия", mlp: "Нейросеть MLP", deep_fuzzy_feature_learning: "Глубокая нейро-нечёткая модель" } as Record<string, string>)[trainingRun.model_kind] ?? trainingRun.model_kind),
            ui("trained revision", "обученная версия"),
          )}
        {expertCorrection && item(
          "MODELS",
          ui("Expert correction", "Экспертная правка"),
          ui(`${expertCorrection.fitted_rule_ids.length} consequents · ${expertCorrection.test_status}`, `${expertCorrection.fitted_rule_ids.length} заключений · ${expertCorrection.test_status}`),
        )}
      </section>}
      {(trainingStudy || trainingRun || stabilityAnalysis || stabilityAnalysisHydrationStatus === "error") && <section>
        <strong>{ui("STUDIES", "Эксперименты")}</strong>
        {trainingStudy ? (
          <div className="object-tree-study">
            {item(
              "STUDIES",
              trainingStudy.name,
              ui(`${trainingStudy.seed_runs.length} seed runs`, `${trainingStudy.seed_runs.length} запусков`),
            )}
            <details className="object-tree-children" open={uiLanguage === "en"} aria-label={ui(`${trainingStudy.name} seed runs`, `${trainingStudy.name}: запуски`)}>
              <summary>{ui("Training runs", "Запуски обучения")}</summary>
              <small>{ui("Trial · declared validation selection", "Эксперимент · выбор по валидации")}</small>
              {trainingStudy.seed_runs.map((run) => (
                <button
                  key={run.run_id}
                  className="object-tree-child"
                  onClick={() => onSelect("STUDIES")}
                >
                  <span>{ui(`SeedRun split ${run.split_seed ?? run.split.split_seed} · train ${run.training_seed ?? run.seed}`, `Разбиение ${run.split_seed ?? run.split.split_seed} · обучение ${run.training_seed ?? run.seed}`)}</span>
                  <small>{run.run_id === trainingStudy.selected_run_id ? ui("selected", "выбран") : uiStatus(run.status)}</small>
                </button>
              ))}
            </details>
          </div>
        ) : trainingRun ? (
          item(
            "STUDIES",
            ui(`Training run ${trainingRun.run_id.slice(0, 8)}`, `Обучение ${trainingRun.run_id.slice(0, 8)}`),
            ui(`${trainingRun.trajectory.length} epochs`, `${trainingRun.trajectory.length} эпох`),
          )
        ) : null}
        {stabilityAnalysis && item("STUDIES", ui("Study Stability Analysis", "Анализ устойчивости"), ui(`${stabilityAnalysis.case_count} validation cases · HCIR ${stabilityAnalysis.high_confidence_instability_rate === null ? "N/A" : `${(stabilityAnalysis.high_confidence_instability_rate * 100).toFixed(1)}%`}`, `${stabilityAnalysis.case_count} случаев валидации · HCIR ${stabilityAnalysis.high_confidence_instability_rate === null ? "Н/Д" : `${(stabilityAnalysis.high_confidence_instability_rate * 100).toFixed(1)}%`}`))}
        {!stabilityAnalysis && stabilityAnalysisHydrationStatus === "error" && <div className="tree-empty" role="alert"><span>{ui("Saved stability analysis lookup unavailable.", "Анализ устойчивости недоступен.")} {stabilityAnalysisHydrationError}</span><button onClick={onRetryStabilityAnalysis}>{ui("Retry stability check", "Повторить проверку")}</button></div>}
      </section>}
      {(analysisEvaluation || stabilityGatePolicy || analysisComparison || calibrationTransform || decisionThreshold || finalTestEvaluation || sliceAnalysis || generalization || previousAnalyses.length > 0 || (projectName && lineageStatus === "error")) && <section>
        <strong>{ui("ANALYSES", "Анализ")}</strong>
        {visibleAnalyses.map((entry) => <div key={entry.key}>{item("ANALYSES", entry.label, entry.detail)}</div>)}
        {stabilityGatePolicy && item("ANALYSES", ui("Stability-Aware Review Gate", "Порог проверки устойчивости"), ui(`${stabilityGatePolicy.decisions.filter((item) => item.disposition === "REVIEW").length} REVIEW`, `${stabilityGatePolicy.decisions.filter((item) => item.disposition === "REVIEW").length} на проверку`))}
        {analysisComparison && item("ANALYSES", ui("Model comparison", "Сравнение моделей"), ui(`${analysisComparison.metric_rows.length} subjects`, `${analysisComparison.metric_rows.length} объекта`))}
        {lineageStatus === "error" && <div className="tree-empty" role="alert" data-testid="analysis-history-error"><span>{ui("Saved result history unavailable.", "История сохранённых результатов недоступна.")} {lineageError}</span>{onRetryLineage && <button onClick={onRetryLineage}>{ui("Retry history", "Повторить загрузку истории")}</button>}</div>}
        {lineageStatus === "loading" && boundAnalyses.length > 0 && <small role="status">{ui("Loading saved result history…", "Загрузка истории результатов…")}</small>}
        {previousAnalyses.length > 0 && <details className="object-tree-history" data-testid="previous-analysis-history"><summary>{ui("Previous results", "Предыдущие результаты")} · {previousAnalyses.length}</summary>{previousAnalyses.map(({node, runId, modelKind, datasetFingerprint}) => <p key={node.id} data-testid="previous-analysis-entry" data-analysis-id={node.object_id ?? undefined} data-run-id={runId ?? undefined} data-model-kind={modelKind ?? undefined} data-dataset-fingerprint={datasetFingerprint ?? undefined}><span>{historyLabel(node.kind)}{node.kind === "decision_threshold" && node.label.startsWith("Decision threshold · ") ? ` · ${node.label.split(" · ")[1]}` : ""} · {node.object_id?.slice(0, 12)}</span><small>{historyDetail(node.detail)} · {ui("run", "запуск")} {runId?.slice(0, 8) ?? ui("unknown", "неизвестен")} · {modelKind ?? ui("model unavailable", "модель недоступна")} · {ui("dataset", "набор данных")} {datasetFingerprint?.slice(0, 12) ?? ui("unknown", "неизвестен")}</small></p>)}</details>}
        {sliceAnalysis && item("ANALYSES", ui("Slice analysis", "Анализ срезов"), ui(`${sliceAnalysis.results.length} slices · ${sliceAnalysis.metric}`, `${sliceAnalysis.results.length} срезов · ${sliceAnalysis.metric}`))}
        {generalization && item("ANALYSES", ui("Generalization contract", "Область применимости"), generalization.contract.frozen_at ? ui("frozen", "зафиксирована") : ui("draft", "черновик"))}
      </section>}
      {(evaluation || treeEvidence || explanation || explanationCheck || behaviorResult || reproducibility || exhaustive || assurance || traceCount > 1 || evaluationStatus === "error" || treeEvidenceHydrationStatus === "error") && <section>
        <strong>{ui("EVIDENCE", "Доказательства")}</strong>
        {evaluation ? (
          item("EVIDENCE", ui("Exact trace", "Точный расчёт"), evaluation.evaluation.output_name)
        ) : evaluationStatus === "error" ? (
          <div className="tree-empty" role="alert"><span>{ui("Saved trace lookup unavailable.", "Сохранённый расчёт недоступен.")} {evaluationError}</span><button onClick={onRetryEvaluation}>{ui("Retry trace check", "Повторить проверку")}</button></div>
        ) : null}
        {treeEvidence && item("EVIDENCE", ui("Exact tree path", "Путь дерева"), ui(`leaf ${treeEvidence.leaf_id}`, `лист ${treeEvidence.leaf_id}`))}
        {!treeEvidence && treeEvidenceHydrationStatus === "error" && <div className="tree-empty" role="alert"><span>{ui("Saved tree-path lookup unavailable.", "Путь дерева недоступен.")} {treeEvidenceHydrationError}</span><button onClick={onRetryTreeEvidence}>{ui("Retry tree-path check", "Повторить проверку")}</button></div>}
        {explanation && item("EVIDENCE", ui(`Post-hoc ${explanation.family.replaceAll("_", " ")}`, explanation.family === "occlusion" ? "Вклад признаков: замена значений" : `Объяснение ${explanation.family.replaceAll("_", " ")}`), ui(explanation.epistemic_category, "Локальная оценка вклада"))}
        {explanationCheck && item("EVIDENCE", ui("Explanation check", "Проверка объяснения"), uiStatus(explanationCheck.status))}
        {behaviorResult && item("EVIDENCE", ui("BehaviorSpec run", "Проверка поведения"), ui(`${behaviorResult.status} · revision bound`, `${uiStatus(behaviorResult.status)} · сохранённая версия`))}
        {reproducibility && item("EVIDENCE", ui("Explanation reproducibility", "Воспроизводимость объяснений"), ui(`${reproducibility.run_ids.length} runs · paired`, `${reproducibility.run_ids.length} запусков · попарно`))}
        {exhaustive && item("EVIDENCE", "Exhaustive Lab", exhaustive.exactness_label)}
        {assurance && item("EVIDENCE", "AssuranceCase", assuranceGateSummary(assurance))}
        {traceCount > 1 && (
          <small className="tree-count">{ui(`${traceCount} persisted traces`, `${traceCount} сохранённых расчётов`)}</small>
        )}
      </section>}
    </div>
  );
}
