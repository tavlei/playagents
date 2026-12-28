"""CPU PPO and A2C for discrete actions."""

from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical

from .game import Game
from .validation import check_mask, timeouts


class Policy(nn.Module):
    def __init__(self, features, actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, actions + 1),
        )

    def forward(self, x):
        output = self.net(x)
        return output[..., :-1], output[..., -1]

    @torch.no_grad()
    def act(self, obs, *, action_mask=None):
        logits = self(torch.as_tensor(obs, dtype=torch.float32))[0]
        if action_mask is not None:
            mask = check_mask(action_mask, *logits.shape)
            logits = logits.masked_fill(torch.from_numpy(mask), -torch.inf)
        return logits.argmax(-1).numpy()


class SplitPolicy(Policy):
    """A2C keeps critic gradients out of the actor trunk."""

    def __init__(self, features, actions):
        super().__init__(features, actions)
        self.net[-1] = nn.Linear(64, actions)
        self.value = nn.Sequential(
            nn.Linear(features, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x), self.value(x).squeeze(-1)


def bootstrap_timeouts(game, model, rewards, done, gamma):
    """Bootstrap from the interrupted episode's last observation, then stop GAE."""
    truncated = timeouts(game, done)
    if truncated is None:
        return rewards
    adjusted = rewards.clone()
    adjusted[torch.from_numpy(truncated)] += (
        gamma * model(torch.from_numpy(game.final_obs[truncated]))[1]
    )
    return adjusted


def gae(rewards, done, values, last, gamma=0.99, lam=0.95):
    """Bootstrap ongoing lanes and stop traces at true terminal states."""
    advantages = torch.empty_like(rewards)
    tail = 0.0
    for t in reversed(range(len(rewards))):
        discount = gamma * (~done[t])
        delta = rewards[t] + discount * last - values[t]
        tail = delta + discount * lam * tail
        advantages[t] = tail
        last = values[t]
    return advantages


def train(
    game: Game,
    updates=40,
    seed=0,
    steps=32,
    epochs=4,
    batch=512,
    lr=0.003,
    *,
    algo="ppo",
    timings=None,
    callback=None,
    snapshot=None,
):
    """A2C uses a single full-rollout gradient step. epochs and batch apply to PPO."""
    if algo not in ("ppo", "a2c"):
        raise ValueError("expected ppo or a2c")
    phases = {"simulation": 0.0, "policy": 0.0, "rollout": 0.0, "optimization": 0.0}
    if min(updates, steps, epochs, batch) < 1 or lr <= 0:
        raise ValueError("training parameters must be positive")
    torch.manual_seed(seed)
    model = (Policy if algo == "ppo" else SplitPolicy)(game.features, game.actions)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    offset = snapshot.offset if snapshot else 0
    obs = snapshot.restore(actor=model, opt=opt) if snapshot else game.reset()
    count = steps * game.size
    if algo == "a2c":
        epochs, batch = 1, count
    for update in range(updates):
        started = perf_counter()
        sim = policy_time = 0.0
        samples = []
        masks = []
        gamma = 0.99
        with torch.no_grad():
            for _ in range(steps):
                begin = perf_counter()
                x = torch.from_numpy(obs)
                logits, v = model(x)
                blocked = check_mask(
                    getattr(game, "action_mask", None), game.size, game.actions
                )
                if blocked is not None:
                    mask = torch.tensor(blocked, dtype=torch.bool)
                    logits = logits.masked_fill(mask, -torch.inf)
                    masks.append(mask)
                else:
                    masks.append(None)
                dist = Categorical(logits=logits)
                a = dist.sample()
                logp = dist.log_prob(a)
                actions_np = a.numpy()
                before_step = perf_counter()
                policy_time += before_step - begin
                obs, r, d = game.step(actions_np)
                sim += perf_counter() - before_step
                samples.append(
                    (
                        x,
                        a,
                        logp,
                        v,
                        bootstrap_timeouts(game, model, torch.from_numpy(r), d, gamma),
                        torch.from_numpy(d),
                    )
                )
            states, actions, old, values, rewards, done = map(
                torch.stack, zip(*samples)
            )
            last = model(torch.from_numpy(obs))[1]
            rollout_mask = None
            if any(m is not None for m in masks):
                empty = torch.zeros((game.size, game.actions), dtype=torch.bool)
                rollout_mask = torch.cat([empty if m is None else m for m in masks])
            adv = gae(rewards, done, values, last, gamma)
            returns = (adv + values).flatten()
            adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten()
        collected = perf_counter()
        phases["simulation"] += sim
        phases["policy"] += policy_time
        phases["rollout"] += collected - started - sim - policy_time
        for _ in range(epochs):
            for i in torch.randperm(count).split(batch):
                logits, v = model(states.flatten(0, 1)[i])
                if rollout_mask is not None:
                    logits = logits.masked_fill(rollout_mask[i], -torch.inf)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions.flatten()[i])
                if algo == "ppo":
                    ratio = (logp - old.flatten()[i]).exp()
                    gain = torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i])
                else:
                    gain = logp * adv[i]
                loss = (
                    -gain.mean()
                    + 0.5 * (v - returns[i]).square().mean()
                    - 0.01 * dist.entropy().mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        phases["optimization"] += perf_counter() - collected
        tick = offset + (update + 1) * steps
        if snapshot and snapshot.due(tick):
            snapshot.write(tick, actor=model, opt=opt)
        if callback and (tick % 32 == 0 or update + 1 == updates):
            callback(tick, model)
    if timings is not None:
        timings.update(phases)
    return model.eval()
