# Changelog

## V1.4 Alpha — 2026-12-05

- Integrated PR #11 and the V1.4 Mint archive, including native Gaussian initialization, parameter revisions and warm-start continuation, Sigmoid Flat NF, Deep NF Research routes, and external CSV/XLSX inference.
- Qualified the original Linux x64 source at `5fcf1956d62d8ce4b80c03e0ee4c3f5655c826fb` with fresh installation, backend/frontend, browser, and packaging checks in [CI 47548408260](https://github.com/fims9000/RuFLEX/actions/runs/47548408260). Windows remains experimental.
- [Release scope and evidence](docs/releases/V1_4_ALPHA_RU.md).

### Follow-up Alpha candidate

- Fail closed on mismatched external prediction run, adapter, frozen transform or damaged parent artifact; verify read-only reopen after changing the active dataset.
- Separate the FIS membership legend from the numeric axis and add a real-browser geometry regression.
- Correct current-version guides without rewriting historical receipts or frozen research.
- Add exact checkpoint continuation and immutable scalar parameter overlays for supported Sigmoid Flat and Deep NF regression, preserving Gaussian behavior. Exact commit `23bdf339` passed full backend/frontend, EN/RU browser and fresh Linux installation gates.
- Localize advanced evidence, tree tracing, tensor editor and statistics labels; extend Russian synthetic acceptance and require exact-commit Linux packaging. Latest localization candidate still requires its own CI and package verification.

## 1.3.0-alpha.0 — active local development baseline

This is a development checkpoint, not a stable release. It consolidates
governed dataset/split/preprocessing evidence, adapter-routed runtime replay,
job lifecycle provenance, and persisted evidence navigation in Studio.
Validation and known scientific limitations are recorded in
`docs/PRODUCT_V1_3_STATUS.md`.

## 1.2.0-rc1 — local runtime release candidate

### Added

- Typed adapter identities, immutable runtime snapshots and read-only runtime
  introspection for model adapters, explainers, validators and backends.
- Core-owned generic `FitRequest`/`FitResult` persistence for built-in and
  trusted installed entry-point adapters, with a registry-driven matrix.
- Persisted runtime provenance for new runs, studies, jobs, explanations and
  explanation checks, with read-time legacy compatibility.
- Stable Studio primary action identifiers and a machine-readable inventory.

### Unchanged boundaries

- Dataset roles, train-only preprocessing, final-test firewall, Stability Lab
  semantics and frozen research artifacts are unchanged.

## 1.1.0 — unreleased local release candidate

### Added

- A single inspectable runtime contract for built-in model families, supported
  tasks, accepted parameters, XAI applicability, evidence objects and limits.
- Dynamic Studio model selection and parameter controls driven by that contract.
- Typed capability API endpoints: `/api/models`, `/api/capabilities`, and
  fail-closed individual model/plugin lookups.
- Strict trusted package entry-point discovery for `ruflex.plugins`.
- GitHub CI checks for backend, frontend, core Studio E2E and fresh tracked
  source-archive smoke validation.

### Changed

- The capability contract now reports only tasks that canonical training
  adapters actually support; unsupported multiclass training is not advertised.
- Source-only A01 audit verification fails closed when its separate frozen
  artifact store is unavailable, rather than treating absence as a successful
  scientific audit.

### Unchanged boundaries

- Frozen S01/S02/A01/S03 records are historical scientific evidence and are
  not product-version inputs.
- Validation/final-test separation, Stability Lab semantics, XAI limitations
  and Assurance claim boundaries are unchanged.

## 1.0.1

Product V1.0.1 baseline. See the historical release receipts in `docs/`.
