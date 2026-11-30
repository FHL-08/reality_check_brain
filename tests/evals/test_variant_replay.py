import os
from pathlib import Path

import pytest


def test_replay_captures_optional_http_blackboard(monkeypatch):
    httpx = pytest.importorskip("httpx")
    pack = Path(os.environ.get("RC_PACK", "~/work/reality-check-refs/contestant-pack")).expanduser()
    if not (pack / "runner" / "rc_runner" / "policy_client.py").is_file():
        pytest.skip("Contestant pack runner is required")
    monkeypatch.syspath_prepend(str(pack / "runner"))

    from scripts.variant_replay import ReplayPolicy

    action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
    blackboard = {"current_skill": "pick", "grounded_parts": ["bolt"]}

    def respond(request):
        step = int(request.headers["X-RC-Step"])
        reply = {"step": step, "episode_id": "test", "action": action}
        if step == 0:
            reply["blackboard"] = blackboard
        return httpx.Response(200, json=reply, headers={"X-RC-Episode-Id": "test", "X-RC-Step": str(step)})

    policy = ReplayPolicy("http://local.test", transport=httpx.MockTransport(respond),
                          act_timeout=1.0, connect_timeout=1.0)
    try:
        policy.recording = True
        assert policy.act(b"{}", episode_id="test", step=0, token="").action == action
        assert policy.debug == {"blackboard": blackboard}
        assert policy.act(b"{}", episode_id="test", step=1, token="").action == action
        assert policy.debug is None
    finally:
        policy.close()
