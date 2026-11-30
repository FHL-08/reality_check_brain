# Seat wordings: development set (parser test only)

DEVELOPMENT SET, not held out. This was suite-redteam's first blind set; once published here every
builder could read it, so the lead ruled it a development set (28 Nov). A score on it is not a
held-out score. The held-back sets stay in suite-redteam's build directory and are not published.

150 instructions in 11 families, written by suite-redteam (28 Nov) before reading `_seat_words2`
or its test (the path keeps its old name, `heldout/`; no history rewrite). Each row: `{id, family, instruction, seats, ordered}`. `seats` is one `[seat_id, kind]`
per part moved, in execution order; a `null` seat id means the wording does not fix the size, so
any seat of that kind passes. Kinds: tray, hole_vertical, hex_pocket, washer_on_hole,
washer_on_bolt (seat id `table_target`). Text to seats only: no scenes, no task ids, no rollouts.

`gen.py` writes the JSON. To score a Brain checkout (run from its root), once with the switch off
and once on, into `ho_0.json` and `ho_1.json`:

    python <this dir>/run_ho.py <this dir>/heldout_seat_wordings.json <out>/ho_0.json
    BRAIN_FIX_<NAME>=1 python <this dir>/run_ho.py <this dir>/heldout_seat_wordings.json <out>/ho_1.json
    python <this dir>/score_ho.py <out> <this dir>/heldout_seat_wordings.json
