import json
import shutil
import subprocess

import pytest
import torch

from playagents.playground import build
from playagents.ppo import train
from playagents.pursuit import Pursuit


def test_offline_playground(tmp_path):
    path = tmp_path / "demo.html"
    build(path, seed=7, updates=1)
    text = path.read_text(encoding="utf8")
    assert "__WEIGHTS__" not in text and "4,096 training steps" in text
    assert "https://" not in text
    assert "__SEED__" not in text
    with pytest.raises(ValueError, match="html"):
        build(tmp_path / "demo.pt")


@pytest.mark.skipif(
    not shutil.which("node"), reason="requires Node for JavaScript parity"
)
def test_browser_actions(tmp_path):
    torch.set_num_threads(1)
    page = tmp_path / "play.html"
    build(page, seed=5, updates=1)
    script = page.read_text(encoding="utf8").split("<script>")[1].split("</script>")[0]
    obs = Pursuit(128, seed=11).observe()
    script += "\nconst obs=" + json.dumps(obs.tolist()) + ";\n"
    script += (
        "console.log(JSON.stringify(networks.map(net=>obs.map(x=>action(net,x)))));"
    )
    output = subprocess.run(
        ["node"], input=script, text=True, capture_output=True, check=True, timeout=20
    )
    actual = json.loads(output.stdout)
    for index, (algo, steps) in enumerate([("ppo", 32), ("a2c", 4)]):
        model = train(
            Pursuit(128, 5), seed=5, updates=32 // steps, steps=steps, algo=algo
        )
        assert actual[index] == model.act(obs).tolist()
