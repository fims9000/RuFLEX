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
