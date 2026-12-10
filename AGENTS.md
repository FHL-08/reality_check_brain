# Agent rules for this repo

## Look at the robot before changing code

Pass/fail counts do not explain failures. Every diagnosis and every fix must be grounded in what the robot did and saw.

1. **Record every evaluation episode.** Table runs record episodes through `scripts/record_episode.py`. Recording never changes runtime behaviour. Every failed or false-accept episode gets a recording and an auto-generated health report: held-part tracking, ghosts, airborne duplicates, confidently-wrong objects, and the first moment belief diverged from truth.
2. **Look before you diagnose.** Open the episode in the dashboard (`uv run python tools/dashboard/serve.py <episodes dir>`). If you are an agent without a browser, read the per-episode key-frame PNGs the recorder writes, captured at grasp, release, failure and first divergence. A diagnosis must cite episode, time and frame: what the cameras showed, what the belief said, what the truth was.
3. **No fix without evidence.** A fix must name the mechanism (file:line) and the recorded frames showing it.
4. **Before and after.** After a fix, re-record the same episodes, compare the health reports and key frames, and look at them before running a full table.
5. **Truth is for display only.** Sim truth lives in the recorder output for comparison. Nothing under `brain/` may read it. The AST truth-leak guard enforces this.

## Generalisation & elegance first (IRON-CLAD, ZERO EXCEPTIONS)

This codebase is a **general manipulation framework**, not a solver tuned to one benchmark suite. **Anything that works for a specific case or object class but would need to be changed for a new object is an ENEMY of generalisation and is STRICTLY FORBIDDEN.**

1. **ZERO fallbacks, ZERO switching mechanisms, ZERO multi-pass hacks.** Never write "try A; if A fails, fall back to B", two-pass candidate loops, retry mode switches, or posture/object special-case branches. If a single unified geometric, kinematic, dynamic, or probabilistic formulation does not handle the case, the formulation itself is wrong — fix the unified model rather than stapling a fallback onto it.
2. **First-principles, object-agnostic mechanisms only.** Every perception, grasp, planning, control, and verification mechanism must derive directly from general CAD/mesh geometry, symmetry groups, kinematics, contact physics, or probabilistic inference so it works unchanged on an unseen object, fixture, or task. Never add task-ID checks, part-name/class special cases, or hand-crafted posture switches.
3. **No threshold chasing.** Never nudge a magic number, margin, weight, or discrete grid to flip a failing episode. Ask what invariant or physical model is missing or biased, and replace the heuristic with the exact geometric or probabilistic quantity.
4. **Hard pre-commit generalisation gate.** Before every edit and every commit, explicitly verify:
   - Does this introduce ANY fallback, retry switch, or second-pass branch? If yes, **REJECT IT**.
   - Would this code work without modification on a completely unseen object shape, size, or fixture? If no, **REDESIGN IT**.
   - Does it consolidate into one minimal, unified path instead of duplicating logic across skills? If no, **UNIFY IT**.
