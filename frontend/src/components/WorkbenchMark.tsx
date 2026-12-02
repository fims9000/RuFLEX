// Original local illustrations for choices, not diagrams of a fitted model.
type Mark = "project" | "open" | "data" | "anfis" | "research" | "fis" | "stability" | "linear";
export function WorkbenchMark({ kind }: { kind: Mark }) {
  return <svg className="workbench-mark" viewBox="0 0 128 96" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
    <path d="M12 80H116M22 88V8M106 88V8" stroke="var(--rf-border-strong)" strokeDasharray="2 5" opacity=".55"/>
    {kind === "project" && <>
      <path d="M26 29h27l10 10h40v40H26z" fill="var(--rf-accent-soft)" strokeWidth="2"/>
      <path d="M35 28V12h42l16 16v22H35z" fill="var(--rf-bg-surface)"/><path d="M77 12v16h16M44 21h23M44 32h20"/>
      <path d="M26 40h77v39H26z" fill="var(--rf-accent-soft)"/><path d="M36 70h24M36 64h12" opacity=".55"/>
      <rect x="77" y="46" width="32" height="32" rx="8" fill="var(--rf-action-bg)" stroke="var(--rf-accent)"/><path d="M93 54v16m-8-8h16" stroke="var(--rf-action-text)" strokeWidth="2.4"/>
    </>}
    {kind === "open" && <>
      <path d="M23 77V25h31l10 10h38v42z" fill="var(--rf-accent-soft)" strokeWidth="2"/>
      <path d="M47 13h40v46H47z" fill="var(--rf-bg-surface)"/><path d="M56 23h21m-21 8h21m-21 8h14"/>
      <path d="M23 77 36 42h78l-13 35z" fill="var(--rf-bg-surface)" strokeWidth="2"/>
      <path d="M48 61h26m-7-7 7 7-7 7" stroke="var(--rf-accent)" strokeWidth="2.5"/><path d="M89 51h13m-16 7h13" opacity=".6"/>
    </>}
    {kind === "data" && <>
      <rect x="19" y="16" width="90" height="64" rx="6" fill="var(--rf-bg-surface)"/><path d="M19 31h90M19 47h90M19 63h90M41 16v64M64 16v64M87 16v64" stroke="var(--rf-border-strong)"/>
      <path d="M64 16h23v64H64z" fill="var(--rf-accent-soft)"/><path d="m68 66 5-11 5 5 5-17" strokeWidth="2.5"/><path d="M25 23h10m12 0h10m36 0h10" strokeWidth="2.5"/>
    </>}
    {kind === "anfis" && <>
      <path d="M24 24 54 22M24 24 54 48M24 48 54 22M24 48 54 74M24 72 54 48M24 72 54 74M66 22 97 48M66 48H97M66 74 97 48" stroke="var(--rf-border-strong)"/>
      {[24,48,72].map(y=><circle key={y} cx="23" cy={y} r="6" fill="var(--rf-bg-surface)"/>)}
      {[22,48,74].map(y=><g key={y}><rect x="48" y={y-10} width="25" height="20" rx="4" fill="var(--rf-accent-soft)"/><path d={`M53 ${y+5}Q57 ${y+5} 60 ${y-5}Q63 ${y+5} 68 ${y+5}`}/></g>)}<circle cx="101" cy="48" r="11" fill="var(--rf-action-bg)"/><path d="m96 48 4 4 6-8" stroke="var(--rf-action-text)" strokeWidth="2"/>
    </>}
    {kind === "research" && <><path d="M22 12v67h89" stroke="var(--rf-border-strong)"/><path d="M32 79V54h15v25m10 0V30h15v49m10 0V43h15v36" fill="var(--rf-accent-soft)" strokeWidth="2"/><path d="m30 45 34-22 26 9 18-12" stroke="var(--rf-illustration-secondary)" strokeWidth="2"/><circle cx="64" cy="23" r="4" fill="var(--rf-bg-surface)"/></>}
    {kind === "fis" && <><path d="M20 14v65h92" stroke="var(--rf-border-strong)"/><path d="M22 78Q35 75 43 23Q53 75 69 78Z" fill="var(--rf-accent-soft)"/><path d="M51 78Q68 75 80 23Q92 75 111 78" stroke="var(--rf-illustration-secondary)" strokeWidth="2.5"/><path d="M65 15v64" strokeDasharray="3 4"/><circle cx="65" cy="57" r="4" fill="var(--rf-bg-surface)"/></>}
    {kind === "stability" && <><path d="M20 12v67h92" stroke="var(--rf-border-strong)"/><path d="m24 22 19 16 19-4 19 17 26 8v11L81 62 62 49 43 53 24 36z" fill="var(--rf-accent-soft)" stroke="none"/><path d="m24 22 19 16 19-4 19 17 26 8m-83-23 19 17 19-4 19 13 26 8m-83-40 19 15 19-2 19 14 26 8"/><path d="M24 30 43 45 62 43 81 57 107 65" stroke="var(--rf-illustration-secondary)" strokeWidth="2.5"/></>}
    {kind === "linear" && <><path d="M20 12v67h92" stroke="var(--rf-border-strong)"/><path d="m28 72 74-51" strokeWidth="2.5"/>{[[34,63],[47,65],[58,49],[76,38],[91,39],[102,23]].map(([x,y])=><circle key={x} cx={x} cy={y} r="3.5" fill="var(--rf-bg-surface)"/>)}</>}
  </svg>;
}
