# V1.4 Alpha visual baseline decision

Reviewed all seven Linux PNGs from run 47545711469, artifact 15943850383, baseline-only commit 98b1553723e291a70c29e46c2d8f9a818ca038bc. Screens cover dark/light landing, minimum keyboard focus, offline error, 640px/920px compact project and Russian project route. The Mint theme and responsive layout match the intended redesign. The capture job completed seven English and one Russian route test. Historic Windows baselines are untouched. No screenshot tolerance or functional assertion is weakened; strict comparisons still must pass on final CI.

The preceding FIS layout failure at 1440px persisted after CSS attempt 8486798. The next step is a diagnostic reproduction with actual element rectangles, styles and ancestor geometry, not another speculative CSS change.

## FIS overflow minimal reproduction

Using Chromium in the local container, reproduced the same grid, native range control, full-width border-box rule and membership editor row at measured representative column widths (828 and 1295 CSS pixels). Before: at 828px p2 range extends 1.984375px beyond the FIS column (computed UA margin 2px); at 1295px no overflow because p2 is not in the last track. After adding margin:0 to the range selector: no overflow at either width. No clipping, assertion tolerance or scientific changes. This is a reduced reproduction, not proof of full Studio acceptance; the focused real-browser run is still required.

## Follow-up native routes and theme switch

Run 47545136628 confirms all four Russian native initialization cases after selector fixes (32 Russian cases passed, only stale visual baseline failed). Four EN native edit/expert tests reached the saved-object recovery step and timed out because the exact persisted lineage list is now in History, not Project. Tests now select History and still require the exact revision/batch ID, subsequent read-only protection, validation data and integrity. A separate transient dark-entry contrast failure showed light backgrounds (#bfe8d5 / #ffffff) under dark text color #e9f3ed. A minimal local Chromium reproduction of the actual tokens and transition confirmed foreground changed immediately while background retained the old value; removing the background-color transition switches both atomically. No Axe rule or threshold changed. The previous diagnostic job failed before launching Chromium because install and execution used different caches; both now use the same explicit PLAYWRIGHT_BROWSERS_PATH.

## Final acceptance checkpoint

Run 47546838663: all 17 targeted real-browser tests passed (including strict visual comparisons, accessibility, FIS controls and native model edit/recovery). Full EN suite 129 passed and one failed because the E2E-06 startup test expected the obsolete V1.4 Beta Candidate label; full RU suite 33 passed. All other ten required CI checks succeeded, including full backend, fresh Linux installation, real launcher smoke and npm audit (0 vulnerabilities). The startup test now explicitly expects V1.4 Alpha without weakening its backend connectivity or brand checks. The one-shot release closeout requires a green exact-commit run, validates archive checksum, source SHA and archive bytes, then uses a non-force fast-forward only against the original unchanged master. Historical evidence and Windows experimental scope remain unchanged.
