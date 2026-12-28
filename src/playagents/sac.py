"""CPU Soft Actor-Critic with twin critics, replay and a squashed Gaussian."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .validation import timeouts


def network(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )


class Actor(nn.Module):
    continuous = True

    def __init__(self, features, actions):
        super().__init__()
        self.net = network(features, 2 * actions)

    def forward(self, x):
        return self.net(x).chunk(2, dim=-1)[0].tanh()

    def sample(self, x):
        mean, log_std = self.net(x).chunk(2, dim=-1)
        dist = Normal(mean, log_std.clamp(-5, 1).exp())
        z = dist.rsample()
        correction = 2 * (np.log(2) - z - F.softplus(-2 * z))
        return z.tanh(), (dist.log_prob(z) - correction).sum(-1)

    @torch.no_grad()
    def act(self, obs):
        return self(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def train(
    game,
    *,
    steps=1280,
    seed=0,
    batch=256,
    capacity=65536,
    alpha=0.12,
    timings=None,
    callback=None,
    snapshot=None,
):
    if (
        not getattr(game, "continuous", False)
        or min(steps, batch) < 1
        or capacity < max(game.size, batch)
        or not np.isfinite(alpha)
        or alpha < 0
    ):
        raise ValueError(
            "SAC requires continuous controls, positive steps and sufficient replay capacity"
        )
    torch.manual_seed(seed)
    n, f, a = game.size, game.features, game.actions
    offset = snapshot.offset if snapshot else 0
    if (offset + steps) * n < batch:
        raise ValueError(
            "SAC needs at least one replay batch (increase steps or lanes)"
        )
    actor = Actor(f, a)
    critics = nn.ModuleList([network(f + a, 1) for _ in range(2)])
    target = deepcopy(critics).requires_grad_(False)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=0.001)
    q_opt = torch.optim.Adam(critics.parameters(), lr=0.001)
    replay = torch.empty(capacity, 2 * f + a + 2)
    objects = {
        "actor": actor,
        "critics": critics,
        "target": target,
        "pi_opt": pi_opt,
        "q_opt": q_opt,
    }
    if snapshot and snapshot.initial is not None:
        restored = snapshot.initial["state"]["replay"]
        count = min(offset * n, capacity)
        if restored.shape != replay[:count].shape:
            raise ValueError("Inconsistent replay buffer")
        replay[:count].copy_(restored)
    obs = snapshot.restore(**objects) if snapshot else game.reset()
    phases = {"policy": 0.0, "simulation": 0.0, "optimization": 0.0, "rollout": 0.0}

    def q(pair, x, u):
        data = torch.cat((x, u), dim=1)
        return torch.cat([net(data) for net in pair], dim=1)

    for t in range(offset, offset + steps):
        start = perf_counter()
        with torch.no_grad():
            action = (
                torch.rand(n, a) * 2 - 1
                if t < 16
                else actor.sample(torch.from_numpy(obs))[0]
            )
        begin = perf_counter()
        obs2, r, d = game.step(action.numpy())
        replay_obs = obs2
        truncated = timeouts(game, d)
        if truncated is not None:
            replay_obs = obs2.copy()
            replay_obs[truncated] = game.final_obs[truncated]
            d = d & ~truncated
        end = perf_counter()
        replay[(torch.arange(n) + t * n) % capacity] = torch.cat(
            (
                torch.from_numpy(obs),
                action,
                torch.from_numpy(replay_obs),
                torch.from_numpy(r[:, None]),
                torch.from_numpy(d[:, None]),
            ),
            dim=1,
        )
        obs = obs2
        count = min((t + 1) * n, capacity)
        ready = perf_counter()
        if count >= batch:
            x, u, y, reward, done = replay[torch.randint(count, (batch,))].split(
                [f, a, f, 1, 1], 1
            )
            with torch.no_grad():
                next_u, logp = actor.sample(y)
                value = q(target, y, next_u).amin(1) - alpha * logp
                expected = reward + 0.98 * (1 - done) * value[:, None]
            loss = (q(critics, x, u) - expected).square().mean()
            q_opt.zero_grad(set_to_none=True)
            loss.backward()
            q_opt.step()
            critics.requires_grad_(False)
            action, logp = actor.sample(x)
            objective = (alpha * logp - q(critics, x, action).amin(1)).mean()
            pi_opt.zero_grad(set_to_none=True)
            objective.backward()
            pi_opt.step()
            critics.requires_grad_(True)
            with torch.no_grad():
                for old, new in zip(target.parameters(), critics.parameters()):
                    old.lerp_(new, 0.01)
        phases["policy"] += begin - start
        phases["simulation"] += end - begin
        phases["rollout"] += ready - end
        phases["optimization"] += perf_counter() - ready
        if snapshot and snapshot.due(t + 1):
            snapshot.write(t + 1, replay=replay, **objects)
        if callback and ((t + 1) % 32 == 0 or t + 1 == steps + offset):
            callback(t + 1, actor)
    if timings is not None:
        timings.update(phases)
    return actor.eval()
