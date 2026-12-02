import { ReactNode, useEffect, useState } from "react";
import { ChartBar, Cube, Database, Flask, House, ShieldCheck } from "@gravity-ui/icons";
import { StudioTheme } from "../design/tokens";
import { ui } from "../design/language";
import { PanelHeader, StatusBadge } from "../components/StudioPrimitives";

type Props = {
  children: ReactNode;
  workspaceFooter?: ReactNode;
  researchActive?: boolean;
  onOpenResearch?: () => void;
  onOpenHistory?: () => void;
  inspector: ReactNode;
  explorer: ReactNode;
  theme: StudioTheme;
  setTheme: (theme: StudioTheme) => void;
  active: string;
  setActive: (section: string) => void;
  explorerCollapsed: boolean;
  toggleExplorer: () => void;
  inspectorCollapsed: boolean;
  toggleInspector: () => void;
  bottomCollapsed: boolean;
  toggleBottom: () => void;
  projectName?: string;
  status: string;
  error?: string | null;
  onSave?: () => void;
  onClose?: () => void;
  readOnly?: boolean;
  saving?: boolean;
  saveDisabled?: boolean;
  closeDisabled?: boolean;
};
const workbenches = ["PROJECT", "DATA", "MODELS", "STUDIES", "ANALYSES", "EVIDENCE"] as const;
const workbenchIcons = { PROJECT: House, DATA: Database, MODELS: Cube, STUDIES: Flask, ANALYSES: ChartBar, EVIDENCE: ShieldCheck };
const workbenchLabels = { PROJECT: "Проект", DATA: "Данные", MODELS: "Модели", STUDIES: "Обучение", ANALYSES: "Анализ", EVIDENCE: "Доказательства" };
const workbenchRailLabels = workbenchLabels;
const workbenchDisplayEn = { PROJECT: "Project", DATA: "Data", MODELS: "Models", STUDIES: "Training", ANALYSES: "Analysis", EVIDENCE: "Evidence" };
const releaseVersion = "V1.4 Beta Candidate";
export function AppShell({
  children,
  workspaceFooter,
  researchActive = false,
  onOpenResearch,
  onOpenHistory,
  inspector,
  explorer,
  theme,
  setTheme,
  active,
  setActive,
  explorerCollapsed,
  toggleExplorer,
  inspectorCollapsed,
  toggleInspector,
  bottomCollapsed,
  toggleBottom,
  projectName,
  status,
  error,
  onSave,
  onClose,
  readOnly,
  saving = false,
  saveDisabled = false,
  closeDisabled = false,
}: Props) {
  useEffect(() => {
    document.documentElement.dataset.ruflexTheme = theme;
    localStorage.setItem("ruflex.theme", theme);
  }, [theme]);
  const hasProject = Boolean(projectName);
  const [compactMenuOpen, setCompactMenuOpen] = useState(false);
  useEffect(() => { if (!hasProject) setCompactMenuOpen(false); }, [hasProject]);
  const selectedLabel = active === "HISTORY" ? ui("History", "История") : researchActive ? ui("Research", "Исследования") : ui(workbenchDisplayEn[active as keyof typeof workbenchDisplayEn] ?? active, workbenchLabels[active as keyof typeof workbenchLabels] ?? active);
  return (
    <main className={`app-shell ${hasProject ? "project-workbench" : "projectless"} ${explorerCollapsed ? "explorer-collapsed" : ""} ${inspectorCollapsed ? "inspector-collapsed" : ""} ${bottomCollapsed ? "bottom-collapsed" : ""}`}>
      <header className="command-bar">
        <div className="brand"><img className="brand-mark ribbon-mark" src="/ribbon.png" alt="" aria-hidden="true"/><strong>RuFLEX</strong><span className="version">{releaseVersion}</span></div>
        <div className="project-identity">
          {hasProject && <><span className="project-divider" aria-hidden="true">/</span><strong title={projectName}>{projectName}</strong>{readOnly && <StatusBadge tone="warning">{ui("Read only", "Только чтение")}</StatusBadge>}</>}
        </div>
        <div className="command-actions">
          {hasProject && <button className="tool-button save-project" disabled={readOnly || saveDisabled} onClick={onSave}>{saving ? ui("Saving…", "Сохранение…") : ui("Save", "Сохранить")}</button>}
          {hasProject && <button className="tool-button" disabled={closeDisabled} onClick={onClose}>{ui("Close", "Закрыть")}</button>}
          <button className="icon-button theme-toggle" aria-label={ui("Toggle theme", "Сменить тему")} title={ui("Toggle theme", "Сменить тему")} onClick={() => setTheme(theme === "light" ? "dark" : "light")}>
            {theme === "light" ? <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M20.5 14.5A9 9 0 0 1 9.5 3.5 9 9 0 1 0 20.5 14.5Z"/></svg> : <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/></svg>}
          </button>
        </div>
      </header>
      {hasProject && <div className="workspace-navigation">
        <button type="button" className="tool-button compact-menu-toggle" aria-expanded={compactMenuOpen} aria-controls="studio-workbench-navigation" onClick={() => setCompactMenuOpen(!compactMenuOpen)}>{ui("Sections", "Разделы")} · {selectedLabel} <span aria-hidden="true">{compactMenuOpen ? "▴" : "▾"}</span></button>
        <nav id="studio-workbench-navigation" className={`activity-rail ${compactMenuOpen ? "compact-menu-open" : ""}`} aria-label={ui("Workbench navigation", "Разделы Studio")}>
          {workbenches.map((section) => {
            const Icon = workbenchIcons[section];
            const selected = active === section && !(section === "STUDIES" && researchActive);
            return <button key={section} className={selected ? "active" : ""} onClick={() => { setActive(section); setCompactMenuOpen(false); }} title={ui(section, workbenchLabels[section])} aria-label={ui(section.slice(0, 1), workbenchLabels[section])} aria-description={ui(`Open ${section.toLowerCase()} workspace`, `Открыть раздел «${workbenchLabels[section]}»`)} aria-current={selected ? "page" : undefined}><Icon className="rail-icon" aria-hidden="true"/><span className="rail-label" aria-hidden="true">{ui(workbenchDisplayEn[section], workbenchRailLabels[section])}</span></button>;
          })}
          {onOpenResearch && <button type="button" className={researchActive ? "active" : ""} aria-current={researchActive ? "page" : undefined} title={ui("Research", "Исследования")} onClick={() => { onOpenResearch(); setCompactMenuOpen(false); }}><Flask className="rail-icon" aria-hidden="true"/><span className="rail-label">{ui("Research", "Исследования")}</span></button>}
          {onOpenHistory && <button type="button" className={active === "HISTORY" ? "active" : ""} aria-current={active === "HISTORY" ? "page" : undefined} title={ui("History", "История")} onClick={() => { onOpenHistory(); setCompactMenuOpen(false); }}><svg className="rail-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M4 11a8 8 0 1 1 2 6M4 5v6h6m2-4v6l4 2"/></svg><span className="rail-label">{ui("History", "История")}</span></button>}
        </nav>
        <div className="context-tools" aria-label={ui("Workspace tools", "Инструменты рабочего окна")}>
          <button className="tool-button panel-toggle" aria-label={explorerCollapsed ? ui("Show project explorer", "Показать дерево проекта") : ui("Hide project explorer", "Скрыть дерево проекта")} aria-pressed={!explorerCollapsed} onClick={toggleExplorer}><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/><path d="M7 4v12m-2-9h.1m-0.1 3h.1"/></svg>{ui("Tree", "Дерево")}</button>
          <button className="tool-button panel-toggle" aria-label={inspectorCollapsed ? ui("Show properties", "Показать свойства") : ui("Hide properties", "Скрыть свойства")} aria-pressed={!inspectorCollapsed} onClick={toggleInspector}><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/><path d="M13 4v12"/></svg>{ui("Details", "Свойства")}</button>
          <button className="tool-button panel-toggle" aria-label={bottomCollapsed ? ui("Show jobs panel", "Показать задачи") : ui("Hide jobs panel", "Скрыть задачи")} aria-pressed={!bottomCollapsed} onClick={toggleBottom}><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/><path d="M3 11h14"/></svg>{ui("Jobs", "Задачи")}{error && <span className="tool-error-dot" aria-label={ui("Error", "Ошибка")}/>}</button>
        </div>
      </div>}
      <aside className="tool-window explorer" hidden={!hasProject || explorerCollapsed}>
        <PanelHeader title={ui("PROJECT EXPLORER", "Дерево проекта")} actions={<button className="icon-button" aria-label={ui("Collapse explorer", "Свернуть дерево проекта")} onClick={toggleExplorer}>×</button>}/>
        <div className="explorer-body">{explorer}</div>
      </aside>
      <section className={`workspace${workspaceFooter ? " workspace-with-footer" : ""}`}>{workspaceFooter ? <><div className="workspace-scroll">{children}</div>{workspaceFooter}</> : children}</section>
      <aside className="tool-window inspector" hidden={!hasProject || inspectorCollapsed}>
        <PanelHeader title={ui("PROPERTIES", "Свойства")} actions={<button className="icon-button" aria-label={ui("Collapse properties", "Свернуть свойства")} onClick={toggleInspector}>×</button>}/>
        <div className="inspector-body">{inspector}</div>
      </aside>
      <section className="tool-window bottom-panel" hidden={!hasProject || bottomCollapsed}>
        <PanelHeader title={ui("JOBS & PROBLEMS", "Задачи и ошибки")} actions={<button className="icon-button" aria-label={ui("Collapse jobs panel", "Свернуть задачи")} onClick={toggleBottom}>×</button>}/>
        <div className="bottom-body" role={error ? "alert" : "status"}>{error ?? ui("No active jobs", "Нет активных задач")}</div>
      </section>
      <footer className="status-strip"><span className="status-message" title={status}>{status}</span>{hasProject && bottomCollapsed && error && <button type="button" className="status-error" title={error} onClick={toggleBottom}>{ui("Error · details", "Ошибка · подробности")}</button>}</footer>
    </main>
  );
}
