import { useEffect, useState } from "react";
import { studioApi, type ModelCapabilityContract } from "../../api";
import { Button, StatusBadge, EmptyState } from "../../components/StudioPrimitives";
import { WorkbenchMark } from "../../components/WorkbenchMark";
import { ui } from "../../design/language";

const names: Record<string, string> = {
  mamdani: "Нечёткая система Mamdani",
  sugeno: "Нечёткая система Sugeno",
  linear: "Логистическая / линейная регрессия",
  decision_tree: "Дерево решений",
  random_forest: "Случайный лес",
  gradient_boosting: "Градиентный бустинг",
  mlp: "Многослойный перцептрон (MLP)",
  flat_neuro_fuzzy: "Нейро-нечёткая модель ANFIS",
  deep_fuzzy_feature_learning: "Глубокая нечёткая модель признаков",
};

// A read-only presentation of the same runtime catalog used by Training.
// Training and Research retain their own authoritative compatibility gates.
export function ModelCatalog() {
  const [models, setModels] = useState<ModelCapabilityContract[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setModels(null); setError(null);
    studioApi.getModels().then(value => { if (live) setModels(value); })
      .catch((reason: unknown) => { if (live) setError(reason instanceof Error ? reason.message : String(reason)); });
    return () => { live = false; };
  }, [attempt]);
  return <section className="mint-catalog" aria-label={ui("Runtime model catalog", "Каталог доступных моделей")} data-testid="mint-model-catalog">
    {error !== null ? <div className="error" role="alert"><strong>{ui("Could not load model catalog", "Не удалось загрузить каталог моделей")}</strong><p>{error}</p><Button view="outlined" onClick={() => setAttempt(n => n + 1)}>{ui("Retry catalog", "Повторить загрузку каталога")}</Button></div> : models === null ? <p role="status">{ui("Loading model catalog…", "Загрузка каталога моделей…")}</p> : !models.length ? <EmptyState title={ui("No model adapters reported", "Каталог пуст")}>{ui("Check the runtime configuration.", "Проверьте конфигурацию среды.")}</EmptyState> : <div className="mint-catalog-grid">{models.map(model => <article key={model.key} className="mint-model-card">
      <div className="mint-model-card-top"><WorkbenchMark kind={model.key === "mamdani" || model.key === "sugeno" ? "fis" : model.key.includes("fuzzy") ? "anfis" : model.key === "linear" ? "linear" : "research"}/><StatusBadge tone={model.available ? "success" : "warning"}>{model.available ? ui("Adapter available", "Адаптер доступен") : ui("Unavailable", "Недоступен")}</StatusBadge></div>
      <h3>{ui(model.display_name, names[model.key] ?? model.display_name)}</h3>
      <p>{model.supported_tasks.map(task => task === "binary_classification" ? ui("Binary classification", "Бинарная классификация") : task === "regression" ? ui("Regression", "Регрессия") : task).join(" · ") || (model.capabilities.editable_components ? ui("Rule-based FIS", "Система нечётких правил") : ui("No declared training task", "Задача обучения не заявлена"))}</p>
      {model.key === "deep_fuzzy_feature_learning" && <small>{ui("Research Studio", "Раздел «Исследования»")}</small>}
      {!model.available && model.unavailability_reason && <p className="property-description">{model.unavailability_reason}</p>}
      <details><summary>{ui("Capabilities and limitations", "Возможности и ограничения")}</summary><p>{model.capabilities.fit ? ui("Training supported", "Поддерживает обучение") : ui("No training capability declared", "Обучение не заявлено")}</p>{model.limitations.map((note, i) => <p key={i}>{note}</p>)}<p className="property-description">{model.provider} · {model.version}</p></details>
    </article>)}</div>}
  </section>;
}
