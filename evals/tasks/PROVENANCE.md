# Provenance of the eval task suite

All task files here are the team's own work, built on the contest pack's public task schema.
Copied third-party task files were removed when this suite moved into reality_check_brain (30 Nov 2026).

## Nearer-the-tray phrasings of gp_03, hv_16 and hv_21 (29 Nov 2026)

Jack's audit found that the "nearer the tray / robot" phrasings of `gp_03_mid_bolt_hole_2decoys`, `hv_16_bolt_m30_hole_2decoys`
and `hv_21_nut_then_bolt_ordered` could be false after reset: the engine picks a conditional phrasing when the drawn margin
to the next part of the same kind is 30 mm or more, and settling could take a 30 mm margin under it. Fixed in the task files
(the engine is unchanged). The goal bolt is now the third part, so `spawn_swap` never moves it, and it spawns beside the fixture
(reference xy 0.60, -0.14, jitter 0.02 x 0.015); the other two parts trade two slots at the far edge (0.72, -0.385 and
0.56, -0.385). In 3000 draws of each of the likely and harsh profiles the goal bolt is nearer the tray than any other bolt in
every draw, by at least 193 mm. The nearer-the-robot phrasings could not be guaranteed (a goal bolt that starts leaning on the
block had 30 to 60 mm margins in about 3% of draws), so they are removed from the three task pools and from the pools of
`profiles/eval.json`, `eval_likely.json`, `eval_bound.json` and `eval_harsh.json`. Goals, decoys, clutter and start poses are unchanged.

## Tier N: coverage tasks (29 Nov 2026)

32 tasks in `tier_n1`-`tier_n8` (`nc_*`, owner `zeus-coverage`), written from the public kit, the engine's documented task
format and our own judgement only, to fill the task families the first 139 tasks covered thinly. No file of another team and
no hidden-task name or content was read for them (contest rule `contestants/RULES.md:66-67`).

| Family | Tasks |
|---|---|
| a. Ordered pairs | `nc_a1` small bolt then large bolt, `nc_a2` large nut then small nut, `nc_a3` bolt to tray then nut to pocket, `nc_a4` nut to pocket then washer over a hole, `nc_a5` nut to tray then bolt standing in the tray |
| b. Size rank among three | `nc_b1`-`nc_b3` largest, smallest and middle washer to the tray, `nc_b4` largest nut to its pocket, `nc_b5`, `nc_b6` smallest and middle bolt to the tray |
| c. Relative size of two | `nc_c1` bigger washer over the largest hole, `nc_c2` smaller washer to the tray, `nc_c3` larger bolt (M30 against M24), `nc_c4` larger nut |
| d. Clutter with same-kind decoys | `nc_d1`-`nc_d4`: four task parts (goal, same-kind decoy, two of other kinds) plus the clutter pool |
| e. Washers over holes | `nc_e1` washer over the smallest hole with the bolt that fits it as decoy, `nc_e2` washer over a hole and bolt to tray, `nc_e3` small washer over a hole and large washer to tray (also `nc_a4`, `nc_c1`) |
| f. Fixed hard start poses | `nc_f1`-`nc_f3` nuts always on edge, `nc_f4` bolt always standing on its head, `nc_f5` both |
| g. Several parts to the tray | `nc_g1` both washers, `nc_g2` both bolts, `nc_g3` all nuts, `nc_g4` nut and washer, each with decoys for the tray |
| h. Wording | every pool mixes terse, polite and numbered forms and the words screw, fastener, hex nut, ring, recess and socket; `nc_h1` is only that |

Decoys: every declared (decoy, seat) pair fires the engine's own decoy rule when the decoy is put in that seat (58 of 58,
29 Nov). The engine never sees a nut seated in a pocket of its own size, and an M20 nut in `hex_m24` behaves the same, so
decoy nuts here are the M16 and M12, which have no pocket of their own. Checked with the engine: the start is never a
success (seeds 0 and 1) and each task's own goal pose succeeds (`evals/tools/check_completable.py`, seeds 0-3, public and harsh eval).
The tasks have no entry in `design_map.json` and no profile pools: under the eval profile they keep their own phrasings.

# Provenance of tier W (`w_*`, packs `tier_w*`)

Written 29 Nov by the tier-w lane. Every task file is our own work, generated from a factor grid. Sources: the
contest pack's `contestants/RULES.md` (the parts, seats, start poses, instruction and scoring sections), `docs/api.md`,
the two public task files, `engine/rc_engine/assets/` (kit and fixture dimensions) and the task schema in
`engine/rc_engine/tasks/tabletop.py`. Nothing else: no other team's repository, not tiers R and XH of this suite, and
no official per-task score (contest rule `contestants/RULES.md:66-67`, do not try to learn the hidden task names or
contents). The grid is the space the public rules allow, not a guess of the judged tasks.

Limits taken from the rules and the schema: a task has 1 or 2 placements (`RULES.md`, scoring), so there is no
3-step task; a washer only starts lying and a nut never starts standing or leaning; a bolt's hole and a nut's pocket
are its own (`RULES.md`: "a part in another part's seat scores nothing"); the small M12-M20 nuts fit no pocket and
only the M20 washer covers a hole (the 20 mm one), so the small parts go to the tray, over that hole or on a bolt.
Tier N (`nc_*`) landed while tier W was being written: ten drafted W tasks with the same parts and goals as a tier N task
were dropped (`left_to_tier_n` in `tier_w_design.json`); the position-worded W tasks reuse two-part scenes of older tasks
on purpose and differ in the instruction pool.
The factor levels of each task and the grid cells left to older tasks are in `tier_w_design.json`.
