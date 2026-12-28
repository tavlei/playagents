import numpy as np
import pytest
import torch

import playagents as pa


@pytest.mark.parametrize(
    ("game", "algo"),
    [
        ("catch", "ppo"),
        ("catch", "a2c"),
        ("pursuit", "ppo"),
        ("pursuit", "a2c"),
        ("formation", "ppo"),
        ("formation", "a2c"),
        ("racing", "sac"),
    ],
)
def test_resume_matches_uninterrupted_training(tmp_path, game, algo):
    def env():
        return pa.make(game, 16, seed=37)

    checkpoint = tmp_path / "run.ckpt"
    full = pa.train(env(), algo, updates=6, seed=123)
    initial = pa.train(env(), algo, updates=3, seed=123, checkpoint=checkpoint)
    saved = pa.load(checkpoint, game)
    obs = env().reset()
    np.testing.assert_array_equal(initial.act(obs), saved.act(obs))
    torch.rand(101)
    ticks = []
    resumed = pa.resume(checkpoint, updates=3, callback=lambda t, _: ticks.append(t))
    assert ticks == [128, 160, 192]
    for name, value in full.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name]), name
    np.testing.assert_array_equal(initial.act(obs), pa.load(checkpoint, game).act(obs))


def test_interrupted_training_has_recoverable_checkpoint(tmp_path):
    checkpoint = tmp_path / "partial.ckpt"

    def stop(ticks, _):
        if ticks == 96:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pa.train(
            pa.make("pursuit", 16),
            updates=5,
            callback=stop,
            checkpoint=checkpoint,
            checkpoint_every=2,
        )
    assert pa.checkpoint_info(checkpoint)["updates"] == 2
    pa.resume(checkpoint, updates=3, checkpoint=checkpoint)
    assert pa.checkpoint_info(checkpoint)["updates"] == 5


def test_uninitialized_replay_is_not_serialized(tmp_path):
    checkpoint = tmp_path / "small.ckpt"
    pa.train(pa.make("racing", 16), updates=1, checkpoint=checkpoint)
    contents = torch.load(checkpoint, weights_only=True)
    replay = contents["state"]["replay"]
    assert len(replay) == 512
    assert replay.untyped_storage().nbytes() == replay.numel() * replay.element_size()


def test_resume_only_accepts_training_files(tmp_path):
    actor = tmp_path / "actor.pt"
    pa.save(pa.train(pa.make("catch", 16), updates=1), actor)
    with pytest.raises(ValueError, match="training checkpoint"):
        pa.resume(actor, updates=1)
    with pytest.raises(ValueError, match="checkpoint_every"):
        pa.train(pa.make("catch"), updates=1, checkpoint=actor, checkpoint_every=0)


def test_no_silent_untrained_sac():
    with pytest.raises(ValueError, match="replay"):
        pa.train(pa.make("racing", 1), updates=1)


def test_failed_write_preserves_prior_model_and_no_partial_files(tmp_path, monkeypatch):
    actor = tmp_path / "actor.pt"
    actor.write_bytes(b"previous")
    model = pa.train(pa.make("catch", 16), updates=1)

    def fail(state, f):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        pa.save(model, actor)
    assert actor.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [actor]


def test_cli_resume_reports_and_preserves_input(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from playagents.cli import main

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["playagents", *map(str, args)])
        main()
        return json.loads(capsys.readouterr().out)

    source = tmp_path / "state.ckpt"
    second = tmp_path / "more.ckpt"
    actor = tmp_path / "model.pt"
    run(
        "train",
        "--game",
        "racing",
        "--seed",
        9,
        "--updates",
        3,
        "--envs",
        32,
        "--checkpoint",
        source,
    )
    data = run(
        "resume", source, "--updates", 2, "--checkpoint", second, "--save", actor
    )
    assert data["completed_updates"] == 5 and data["seed"] == 9
    assert data["mean_laps"] == run("eval", actor, "--game", "racing")["mean_laps"]
    assert data["mean_laps"] == run("eval", second, "--game", "racing")["mean_laps"]
    for args in [
        ("resume", source, "--updates", 1, "--save", source),
        ("resume", source, "--updates", 1),
        ("train", "--seed", -1),
        ("train", "--save", source, "--checkpoint", source),
    ]:
        with pytest.raises(SystemExit) as exc:
            run(*args)
        assert exc.value.code == 2
    assert pa.checkpoint_info(source)["updates"] == 3


def test_sac_replay_ring_wrap(tmp_path):
    # A full ring, a non-aligned write and a mid-episode resume.
    path = tmp_path / "ring.ckpt"

    def env():
        return pa.make("racing", 513, seed=19)

    original = pa.train(env(), updates=6)
    pa.train(env(), updates=5, checkpoint=path)
    continued = pa.resume(path, 1)
    for a, b in zip(original.parameters(), continued.parameters()):
        assert torch.equal(a, b)
