# V1.4 Alpha visual baseline decision

Reviewed all seven Linux PNGs from run 47545711469, artifact 15943850383, baseline-only commit 98b1553723e291a70c29e46c2d8f9a818ca038bc. Screens cover dark/light landing, minimum keyboard focus, offline error, 640px/920px compact project and Russian project route. The Mint theme and responsive layout match the intended redesign. The capture job completed seven English and one Russian route test. Historic Windows baselines are untouched. No screenshot tolerance or functional assertion is weakened; strict comparisons still must pass on final CI.

The preceding FIS layout failure at 1440px persisted after CSS attempt 8486798. The next step is a diagnostic reproduction with actual element rectangles, styles and ancestor geometry, not another speculative CSS change.

## FIS overflow minimal reproduction

Using Chromium in the local container, reproduced the same grid, native range control, full-width border-box rule and membership editor row at measured representative column widths (828 and 1295 CSS pixels). Before: at 828px p2 range extends 1.984375px beyond the FIS column (computed UA margin 2px); at 1295px no overflow because p2 is not in the last track. After adding margin:0 to the range selector: no overflow at either width. No clipping, assertion tolerance or scientific changes. This is a reduced reproduction, not proof of full Studio acceptance; the focused real-browser run is still required.
