import { ui } from "../../design/language";
import { FISEvaluation, TreePathEvidence } from "../../api";
import { ChartSurface } from "../../charts/ChartSurface";
import { EmptyState, StatusBadge } from "../../components/StudioPrimitives";
import { StudioTheme } from "../../design/tokens";

export function TraceWorkspace({
  evaluation,
  previousEvaluation,
  treeEvidence,
  theme,
}: {
  evaluation: FISEvaluation | null;
  previousEvaluation: FISEvaluation | null;
  treeEvidence: TreePathEvidence | null;
  theme: StudioTheme;
}) {
  if (!evaluation && !treeEvidence)
    return (
      <section className="feature-workspace">
        <EmptyState title={ui("No exact trace yet", "Нет сохранённого расчёта")}>{ui("Run the active FIS in Build to inspect its actual computation path.", "Вычислите результат в редакторе FIS.")}</EmptyState>
      </section>
    );
  if (!evaluation && treeEvidence) return <section className="feature-workspace trace-workspace"><div className="feature-toolbar"><div><span className="eyebrow">{ui("EXACT TREE EXECUTION PATH", "Путь дерева решений")}</span><h2>{ui("Leaf ", "Лист ")}{treeEvidence.leaf_id} → {treeEvidence.prediction.toFixed(5)}</h2><p>{ui("This is the exact structural path executed by the persisted Decision Tree. It is not SHAP or a post-hoc attribution.", "Точный путь по сохранённому дереву, не SHAP и не post-hoc объяснение.")}</p></div><StatusBadge tone="success">{ui("exact structural evidence", "Точный путь")}</StatusBadge></div><section className="trace-card"><strong>{ui("Input sample", "Входные значения")}</strong>{Object.entries(treeEvidence.input_sample).map(([name, value]) => <div key={name}><span>{name}</span><code>{value.toFixed(6)}</code></div>)}</section><section className="trace-card"><strong>{ui("Execution nodes", "Узлы дерева")}</strong>{treeEvidence.steps.map((step) => <div key={step.node_id}><span>{ui("Node ", "Узел ")}{step.node_id}: {step.feature_name} ≤ {step.threshold.toFixed(6)}</span><code>{step.value.toFixed(6)} → {step.decision.toUpperCase()}</code></div>)}<div><span>{ui("Leaf ", "Лист ")}{treeEvidence.leaf_id}</span><code>{ui("prediction ", "Прогноз ")}{treeEvidence.prediction.toFixed(6)}</code></div></section>{treeEvidence.class_probabilities && <section className="trace-card"><strong>{ui("Class probabilities", "Вероятности классов")}</strong>{Object.entries(treeEvidence.class_probabilities).map(([name, value]) => <div key={name}><span>{name}</span><code>{value.toFixed(6)}</code></div>)}</section>}</section>;
  const trace = evaluation!.evaluation.trace;
  const previousTrace = previousEvaluation?.evaluation.trace ?? null;
  const membershipChanges = previousTrace ? trace.memberships.flatMap((item) => {
    const before = previousTrace.memberships.find((candidate) => candidate.variable === item.variable);
    return Object.entries(item.memberships).flatMap(([term, value]) => {
      const prior = before?.memberships[term];
      return prior === undefined || Math.abs(prior - value) < 1e-9 ? [] : [{ label: `${item.variable}.${term}`, before: prior, after: value }];
    });
  }) : [];
  const firingChanges = previousTrace ? trace.rules.flatMap((rule) => {
    const prior = previousTrace.rules.find((candidate) => candidate.rule_id === rule.rule_id);
    return !prior || Math.abs(prior.weighted_firing_strength - rule.weighted_firing_strength) < 1e-9 ? [] : [{ label: rule.name, before: prior.weighted_firing_strength, after: rule.weighted_firing_strength }];
  }) : [];
  const outputOption = {
    grid: { left: 42, right: 16, top: 18, bottom: 28 },
    xAxis: { type: "value" as const },
    yAxis: { type: "value" as const, min: 0, max: 1 },
    series: [
      {
        type: "line" as const,
        showSymbol: false,
        areaStyle: {},
        data: trace.output_grid.map((x, index) => [
          x,
          trace.aggregated_membership[index],
        ]),
      },
    ],
  };
  return (
    <section className="feature-workspace trace-workspace">
      <div className="feature-toolbar">
        <div>
          <span className="eyebrow">{ui("E4 · EXACT COMPUTATIONAL TRACE", "Трассировка вычислений")}</span>
          <h2>
            {evaluation!.evaluation.output_name}:{" "}
            {evaluation!.evaluation.output.toFixed(5)}
          </h2>
          <p>{ui("This view reports the actual fuzzy computation. It is not a causal explanation or post-hoc attribution.", "Точный нечёткий вывод, не причинное или post-hoc объяснение.")}</p>
        </div>
        <StatusBadge
          tone={trace.reconstruction_error < 1e-10 ? "success" : "danger"}
        >{ui("Reconstruction ", "Восстановление ")}{trace.reconstruction_error.toExponential(2)}
        </StatusBadge>
      </div>
      <div className="trace-grid">
        <div>
          <h3>{ui("1 · Input memberships", "1 · Принадлежность входов")}</h3>
          {trace.memberships.map((item) => (
            <div className="trace-card" key={item.variable}>
              <strong>
                {item.variable} = {item.value}
              </strong>
              {Object.entries(item.memberships).map(([term, value]) => (
                <div key={term}>
                  <span>{term}</span>
                  <code>{value.toFixed(6)}</code>
                </div>
              ))}
            </div>
          ))}
        </div>
        <div>
          <h3>{ui("2 · Rule firing", "2 · Срабатывание правил")}</h3>
          {trace.rules.map((rule, index) => (
            <div className="trace-card" key={rule.rule_id}>
              <strong>{ui("Rule ", "Правило ")}{index + 1} · {rule.output_term}
              </strong>
              <div>
                <span>{ui("firing", "Срабатывание")}</span>
                <code>{rule.firing_strength.toFixed(6)}</code>
              </div>
              <div>
                <span>{ui("weight", "Вес")}</span>
                <code>{rule.weight.toFixed(3)}</code>
              </div>
              <div>
                <span>{ui("weighted", "Взвешенное")}</span>
                <code>{rule.weighted_firing_strength.toFixed(6)}</code>
              </div>
              {rule.consequent_value !== null && (
                <div>
                  <span>{ui("Sugeno consequent", "Заключение Sugeno")}</span>
                  <code>{rule.consequent_value.toFixed(6)}</code>
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
      {trace.inference_kind === "mamdani" ? (
        <><ChartSurface
          title={ui("3 · Aggregated consequent membership", "3 · Агрегированная принадлежность выхода")}
          option={outputOption}
          theme={theme}
        /><div className="trace-footer"><span>{ui("Centroid · ", "Центр тяжести · ")}{trace.centroid_sampling === "midpoint_cells" ? ui("Midpoint cells", "Середины интервалов") : ui("Inclusive nodes (legacy RuFLEX)", "Узлы с границами (прежний RuFLEX)")}</span><strong>{ui("Resolution ", "Разрешение ")}{trace.centroid_resolution} · Δx {trace.centroid_dx?.toPrecision(6)}</strong></div></>
      ) : (
        <div className="trace-footer">
          <span>{ui("3 · normalized weighted Sugeno output", "3 · Нормированный взвешенный выход Sugeno")}</span>
          <strong>{trace.final_output.toFixed(6)}</strong>
        </div>
      )}
      <div className="trace-footer">
        <span>
          {trace.inference_kind === "mamdani"
            ? ui("4 · centroid", "4 · Центр тяжести")
            : ui("4 · exact reconstruction", "4 · Точное восстановление")}
        </span>
        <strong>{trace.final_output.toFixed(6)}</strong>
        <span className="mono">{ui("semantic hash ", "Хеш модели ")}{trace.semantic_hash.slice(0, 18)}…
        </span>
      </div>
      {previousTrace && <section className="trace-comparison"><div><span className="eyebrow">{ui("TRACE BEFORE / AFTER", "Трасса до и после")}</span><h3>{ui("Actual computation change", "Изменение вычислений")}</h3><p>{ui("Previous output ", "Предыдущий выход ")}{previousTrace.final_output.toFixed(6)}{ui(" → current output ", " → текущий выход ")}{trace.final_output.toFixed(6)}</p></div><div className="trace-change-grid"><div><strong>{ui("Membership changes", "Изменение принадлежностей")}</strong>{membershipChanges.length ? membershipChanges.map((change) => <p key={change.label}><span>{change.label}</span><code>{change.before.toFixed(5)} → {change.after.toFixed(5)}</code></p>) : <p>{ui("No membership degrees changed.", "Степени принадлежности не изменились.")}</p>}</div><div><strong>{ui("Rule firing changes", "Изменение активации правил")}</strong>{firingChanges.length ? firingChanges.map((change) => <p key={change.label}><span>{change.label}</span><code>{change.before.toFixed(5)} → {change.after.toFixed(5)}</code></p>) : <p>{ui("No weighted rule firing changed.", "Взвешенная активация не изменилась.")}</p>}</div></div></section>}
    </section>
  );
}
