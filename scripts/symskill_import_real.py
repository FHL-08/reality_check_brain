"""Convert every LeRobot episode in out/real_dataset into SymSkill episodes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.symskill.real_dataset import convert_dataset

if __name__ == "__main__":
    written = convert_dataset()
    print(f"wrote {len(written)} episodes to {written[0].parent if written else 'nowhere'}")
    kinds = {}
    tasks = {}
    from brain.symskill.episode import iter_episodes

    for ep in iter_episodes(written[0].parent):
        kinds[ep.meta["source_kind_meaning"]] = kinds.get(ep.meta["source_kind_meaning"], 0) + 1
        tasks[ep.task_id] = tasks.get(ep.task_id, 0) + 1
    print("by source kind:", kinds)
    print("by task:", tasks)
