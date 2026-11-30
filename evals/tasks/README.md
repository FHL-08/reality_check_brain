# Coverage tasks

These files cover the published task families and eval-scene robustness. They are not official and are not
a guess of the judged hidden tasks. The folder name is historical. `docs/EVALS.md` describes the whole suite.

## Layout

- `packs/tier_a/`, `packs/tier_b/`, `packs/tier_c/`: three task packs. Each pack has 4 tasks with
  `visibility: "hidden"` and `wire_id` "1" to "4", the same as the judged hidden set.
- Tier A: washer and standing-pose goals (`on`, `pose: standing`).
- Tier B: size words, decoys and hex pockets.
- Tier C: order, position words (`when`), two bolts and hard start poses.

## Rules that the files obey

- The schema is the engine schema (`rc_engine/tasks/tabletop.py`, `TableTask.from_json`). The files use
  no other fields. The engine refuses unknown fields.
- A task has 1 or 2 goals (RULES.md: n = 1 or 2 placements).
- Spawn `xy` is in the task-file layout, the same as the official files. The engine adds
  `LAYOUT_SHIFT` = (-0.066, -0.141) m to put the parts beside the real fixture.
- Clutter never has the kind of a goal part, of an `on` base or of a decoy. This keeps "the nut",
  "the washer" and "the bolt" unique.

## Mount a pack

```sh
cd <practice>/engine
uv run python -m rc_engine --task-packs <repo>/evals/tasks/packs/tier_a
```

Mount one tier at a time: the wire ids repeat across the tiers.

## Check

```sh
uv run --with pytest pytest -q tests/test_predicted_tasks.py
```

The test does the physics and grammar checks in pure Python. When the practice engine is present
(`RC_ENGINE_DIR`, default `~/Downloads/reality-check-practice/engine`), it also loads each pack with
`rc_engine.packs.load_packs` and resets each task for seeds 0 to 3.

## Dropped tasks

- Nut on nut (a nut stacked on a larger nut): the engine schema cannot express it.
- Three-part placements (three nuts, three bolts): the rules allow only 1 or 2 placements.
- A part that starts in a wrong seat: removed by the team.
