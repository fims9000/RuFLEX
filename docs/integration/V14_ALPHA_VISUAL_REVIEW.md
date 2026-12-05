# V1.4 Alpha visual baseline decision

Reviewed all seven Linux PNGs from run 47545711469, artifact 15943850383, baseline-only commit 98b1553723e291a70c29e46c2d8f9a818ca038bc. Screens cover dark/light landing, minimum keyboard focus, offline error, 640px/920px compact project and Russian project route. The Mint theme and responsive layout match the intended redesign. The capture job completed seven English and one Russian route test. Historic Windows baselines are untouched. No screenshot tolerance or functional assertion is weakened; strict comparisons still must pass on final CI.

The preceding FIS layout failure at 1440px persisted after CSS attempt 8486798. The next step is a diagnostic reproduction with actual element rectangles, styles and ancestor geometry, not another speculative CSS change.
