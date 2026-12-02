import { ui } from "../design/language";

export type WorkspaceSection = { id: string; label: string };

// Keep existing scientific forms mounted and reachable. These are section
// links, not role=tab controls: navigation never runs a scientific action,
// changes a selection, opens the TEST gate or discards a draft.
export function WorkspaceSectionNav({ items }: { items: WorkspaceSection[] }) {
  return <nav className="mint-subnav" aria-label={ui("Sections on this page", "Разделы этой страницы")}>
    {items.map(({ id, label }) => <a key={id} href={`#${id}`} onClick={(event) => {
      event.preventDefault();
      const target = document.getElementById(id);
      if (!target) return;
      // Do not open nested details: some have an explicit, read-only loading
      // contract on toggle. The user may choose to open them afterwards.
      target.scrollIntoView({ block: "start", inline: "nearest", behavior: "auto" });
      target.focus({ preventScroll: true });
    }}>{label}</a>)}
  </nav>;
}
