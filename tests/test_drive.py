"""Match every browser racing transition against the Python lane."""

import json
import shutil
import subprocess
from importlib.resources import files

import numpy as np
import pytest

from playagents.racing import Racing


def test_browser_dynamics():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for browser simulation parity")
    js = (files("playagents") / "drive.js").read_text(encoding="utf-8")
    js += """
    const records=JSON.parse(require("node:fs").readFileSync(0, "utf8"));
    const results = records.map(({track,radius,actions})=>{
        let state=drivingState(radius);
        return actions.map(([steer,accel])=>{
            state=driveTick(track,state,steer,accel);
            return Object.values(state);
        });
    });
    console.log(JSON.stringify(results));
    """
    rng = np.random.default_rng(77)
    game = Racing(12, track_seed=42)
    actions = rng.uniform(-1, 1, (game.horizon, game.size, game.actions))
    actions[:, :3] = [[0, 1], [-1, 1], [1, -1]]
    records = [
        {
            "track": game.track[i].tolist(),
            "radius": game.state[i, 1],
            "actions": actions[:, i].tolist(),
        }
        for i in range(game.size)
    ]
    browser = json.loads(
        subprocess.check_output([node, "-e", js], input=json.dumps(records), text=True)
    )
    expected = []
    lane_state = game.state
    for batch in actions:
        _, rewards, _ = game.step(batch)
        expected.append(np.column_stack([lane_state, game.offroad, rewards]))
    np.testing.assert_allclose(
        np.array(browser).transpose(1, 0, 2), expected, atol=1e-12, rtol=0
    )
