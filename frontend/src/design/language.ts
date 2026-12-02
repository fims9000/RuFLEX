// Keep persisted scientific identifiers in English; translate presentation only.
export const uiLanguage = import.meta.env.VITE_RUFLEX_UI_LANG === "ru"
  ? "ru"
  : import.meta.env.VITE_RUFLEX_UI_LANG === "en" || import.meta.env.MODE === "test" ? "en" : "ru";

export const windowsAlpha = import.meta.env.VITE_RUFLEX_WINDOWS_ALPHA === "1";

export function ui(english: string, russian: string): string {
  return uiLanguage === "en" ? english : russian;
}

const statusLabels: Record<string, string> = {
  RANDOM: "Случайное разбиение",
  GROUP: "Разбиение по группам",
  FINAL_TEST_EVALUATED: "Тест выполнен",
  OK: "Рассчитано",
  EMPTY: "Нет примеров",
  ALLOW: "В области применения",
  BLOCK: "Вне области применения",
  UNDECLARED: "Область не задана",
  PASSED_AVAILABLE_CHECKS: "Доступные проверки пройдены",
  NOT_APPLICABLE: "Не применяется",
  NOT_AVAILABLE: "Недоступно",
  SUCCEEDED: "Завершено",
  RUNNING: "Выполняется",
  QUEUED: "Ожидает запуска",
  CANCELLED: "Отменено",
  FROZEN: "Зафиксировано",
  PERSISTED: "Сохранено",
  LOCKED_BY_OTHER_EXPERIMENT: "Тест уже открыт для другой оценки",
  LOCKED_NOT_EVALUATED: "Итоговый тест закрыт",
  USED_PARTIAL: "Тест прерван · частичный результат",
  USED: "Тест использован",
  INTERRUPTED: "Прервано",
  PARTIAL: "Частичный результат",
  VALIDATION: "Валидация",
  TEST: "Тест",
  TRAIN: "Обучение",
  completed: "Завершено",
  succeeded: "Завершено",
  failed: "Сбой",
  running: "Выполняется",
  queued: "Ожидает запуска",
  cancelled: "Отменено",
  feature: "Признак",
  id_candidate: "Идентификатор",
  target: "Цель",
  excluded: "Исключён",
  train_only: "Только обучение",
  PASS: "Пройдено",
  FAIL: "Не пройдено",
  WARN: "Предупреждение",
  WARNING: "Предупреждение",
  FAILED: "Сбой",
  ERROR: "Ошибка",
  SUPPORTED: "Подтверждено",
  UNSUPPORTED: "Не подтверждено",
  "N/A": "Н/Д",
  ACCEPT: "Принять",
  REVIEW: "Проверить",
  LOW_CONFIDENCE: "Низкая уверенность",
  RUN_DISAGREEMENT: "Модели расходятся в решении",
  HIGH_DISPERSION: "Большой разброс вероятностей",
  INSUFFICIENT_RUN_SUPPORT: "Недостаточно сопоставимых обучений",
  OUT_OF_SCOPE: "Вне области применения",
};

export function uiStatus(status: string): string {
  return uiLanguage === "ru" ? statusLabels[status] ?? status : status;
}

// Display labels only. Metric keys and numeric values remain canonical in API and persistence.
const metricLabelsRu: Record<string, string> = {
  accuracy: "Доля верных ответов", precision: "Точность положительных ответов", recall: "Полнота",
  f1: "F1", roc_auc: "ROC AUC", mse: "MSE", rmse: "RMSE", mae: "MAE", r2: "R²",
  brier: "Brier", brier_score: "Brier", log_loss: "Логарифмическая потеря",
};
export function uiMetric(metric: string, english = metric): string {
  return ui(english, metricLabelsRu[metric] ?? metric);
}

// Translate known job messages without changing persisted receipts or suppressing unknown diagnostics.
const evidenceJobMessagesRu: Record<string, string> = {
  "Queued for frozen execution backend.": "Задача ожидает запуска.",
  "Frozen execution backend started persisted evidence operation.": "Задача выполняется.",
  "Requested evidence operation persisted its canonical output.": "Результат сохранён.",
  "Evidence operation did not confirm a successful durable result.": "Не удалось подтвердить сохранение результата.",
  "Interrupted or unconfirmed job. Last durable record retained.": "Задача прервана или не подтверждена. Последняя запись сохранена.",
  "JOB_OUTCOME_UNCERTAIN: No active executor; inspect saved evidence before any new calculation.": "Результат задачи не подтверждён: исполнитель не активен. Проверьте сохранённые результаты перед новым расчётом.",
  "Persisted operation": "Сохранённая задача",
  "prediction": "Прогноз", "probability": "Вероятность", "raw_score": "Исходная оценка",
};
export function uiEvidenceMessage(message: string): string {
  return ui(message, evidenceJobMessagesRu[message] ?? message);
}
