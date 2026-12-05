# RuFLEX V1.4 integration candidate

## Ancestry and scope

- Original master: `2333ca7b9961efccd8ca4db87db9ffa553a4285a`.
- PR #11: `77823d4e0c10162d3c186223bf25e914a27c42f5`.
- Windows archive SHA-256: `a0a86c809d254cc7d0e84a2e78b9dd8ce7d4e375f8882d576b97a4524e68b513`.
- Linux archive SHA-256: `cd1fe22b80bfcf28eafdc9d582c91e526cff541de839053c67d540a278f09a70`.
- Reconstructed V1.4 snapshot (not the claimed upstream commit): `4e88866970cb6692ef74beb81cca3707829f5577`.

The archive was overlaid on its declared base without deleting absent files. Both archive manifests were verified. The Linux archive was the superset; its application code agrees with Windows. A three-way Git merge retained PR #11 plus the V1.4 runtime, Mint interface, launcher, tests and documentation. Historical archive receipts are under `docs/integration/v14-source/`; they describe the original delivery, not this merge.

Nineteen textual conflicts were resolved. Exact existing research, experiments, article and research documentation files are preserved from the PR integration parent. The union of the two source API operation inventories and of Python test functions is retained. The merged UI action inventory covers 107 actions. These are static inventory checks, not qualification of every action.

## Design boundaries

- Initial Gaussian parameter editing, warm starts, strict expert rules, evidence and artifact lineage from PR #11 remain available on the supported native scalar regression path. Sigmoid and Deep NF training/inference/inspection retain their V1.4 routes; their expert weight editing is not asserted or enabled. Explicit initialization remains prototype-mode Gaussian only.
- Shared artifact-index locking, job metadata, exact checkpoints and frozen TRAIN/VALIDATION/TEST provenance are retained. External predictions do not open the original TEST partition.
- Deep NF is registered in the adapter catalog; membership validation remains on the adapter training path rather than adding model-name dispatch to the canonical training entry point. Prediction and statistics load training lazily to keep canonical startup free of PyTorch and legacy UI imports.
- Installer scripts and locked frontend dependencies are preserved. Internal package versions are intentionally unchanged until a qualified release.
- The archived launcher log retains its exact trailing blank line; only that historical path is exempt from the blank-at-EOF whitespace rule. Source-wide diff checks remain enabled.

## Qualification

First full Python run before the last fixes: 931 passed, 8 skipped, 3 failed. The failures were the expected registry inventory, forbidden name dispatch, and forbidden eager startup import. All were addressed; a focused rerun covering them plus external prediction, statistics and a new joint Gaussian/Sigmoid regression passed 48 tests. Full post-fix backend results and browser/build/security status must be recorded separately. Do not treat the candidate as a stable release, a fully qualified installer, or a new frozen scientific experiment.

## Alpha qualification gate

The integrated branch is a descendant of both PR #11 and the reconstructed archive (neither comparison reports removed paths). Internal package versions now target 1.4.0a0 / 1.4.0-alpha.0; only the two root npm version fields and the corresponding installer lock checksum changed, not the dependency graph. Historical receipts above remain historical. The Linux release artifact is generated only after all required CI jobs including fresh install, real Vite/Chromium launcher, full EN/RU Playwright and strict visual checks pass. Windows is experimental and not a gate. No frozen research artifacts or claims are changed.

Original npm lock SHA256: `83a0dd37eefb30667ff4477a8d27064b6326cf01c179b7d9a206f425ce2b0010`. Alpha metadata-only lock SHA256: `bb9bdd29e48634563c5cfb71b01b2544b8f5ba831a96f86bebda7f13e406423f`.
