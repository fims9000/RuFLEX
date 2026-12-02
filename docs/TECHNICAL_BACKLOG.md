# RuFLEX technical backlog (02B)

## SEC-01 — glob, development tooling

- Evidence: actual Windows receipt of 02A, `WINDOWS_RECEIPT_20261201T121057200821Z.zip`, `npm-audit-all.json`, `npm-audit-production.json`.
- Locked version: glob 14.0.3; affected >=13.0.5 <=14.0.5; severity moderate; GHSA-qxr8-q827-836c, advisory source 1250818, CWE-400/405/770. Ignore patterns lack the braceExpandMax limit applied to pattern.
- Dependency chain: Storybook development tooling, `@joshwooding/vite-plugin-react-docgen-typescript` via existing glob override. The production-only audit had zero vulnerabilities. This is not a claim of zero risk for development workflows or future dependency resolution.
- Disposition: accepted backlog, no dependency changes. Do not run untrusted glob patterns in development tooling. Review a targeted compatible update when authorized, then build Storybook, run Vitest and browser tests, repeat production and all-dependency audits. FULL reports any new/unknown advisory or production finding for review. No mass forced update.

## SCI-01 — original research archive availability

The named Bank Marketing contract is restored byte-for-byte. The accepted development/runtime snapshot omits the original broad research, experiments and article documentation trees. Keep historical artifacts in a separately verified archival checkout; see delivery inventory and report. Never synthesize replacement results or rerun historical TEST.
