# Agent rules for this repo

## Look at the robot before changing code

Pass/fail counts do not explain failures. Every diagnosis and every fix must be grounded in what the robot did and saw.

1. **Record every evaluation episode.** Table runs record episodes through `scripts/record_episode.py`. Recording never changes runtime behaviour. Every failed or false-accept episode gets a recording and an auto-generated health report: held-part tracking, ghosts, airborne duplicates, confidently-wrong objects, and the first moment belief diverged from truth.
2. **Look before you diagnose.** Open the episode in the dashboard (`uv run python tools/dashboard/serve.py <episodes dir>`). If you are an agent without a browser, read the per-episode key-frame PNGs the recorder writes, captured at grasp, release, failure and first divergence. A diagnosis must cite episode, time and frame: what the cameras showed, what the belief said, what the truth was.
3. **No fix without evidence.** A fix must name the mechanism (file:line) and the recorded frames showing it.
4. **Before and after.** After a fix, re-record the same episodes, compare the health reports and key frames, and look at them before running a full table.
5. **Truth is for display only.** Sim truth lives in the recorder output for comparison. Nothing under `brain/` may read it. The AST truth-leak guard enforces this.
