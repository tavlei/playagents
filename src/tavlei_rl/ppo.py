"""CPU PPO with a shared actor/critic trunk for discrete actions."""

import torch
from torch import nn
from torch.distributions import Categorical

from .game import Game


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
    def act(self, obs):
        return self(torch.as_tensor(obs))[0].argmax(-1).numpy()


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


def train(game: Game, updates=40, seed=0, steps=32, epochs=4, batch=512, lr=0.003):
    if min(updates, steps, epochs, batch) < 1 or lr <= 0:
        raise ValueError("training parameters must be positive")
    torch.manual_seed(seed)
    model = Policy(game.features, game.actions)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    obs = game.reset()
    count = steps * game.size
    for _ in range(updates):
        samples = []
        with torch.no_grad():
            for _ in range(steps):
                x = torch.from_numpy(obs)
                logits, v = model(x)
                dist = Categorical(logits=logits)
                a = dist.sample()
                obs, r, d = game.step(a.numpy())
                samples.append(
                    (
                        x,
                        a,
                        dist.log_prob(a),
                        v,
                        torch.from_numpy(r),
                        torch.from_numpy(d),
                    )
                )
            states, actions, old, values, rewards, done = map(
                torch.stack, zip(*samples)
            )
            last = model(torch.from_numpy(obs))[1]
            adv = gae(rewards, done, values, last)
            returns = (adv + values).flatten()
            adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten()
        for _ in range(epochs):
            for i in torch.randperm(count).split(batch):
                logits, v = model(states.flatten(0, 1)[i])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(actions.flatten()[i]) - old.flatten()[i]).exp()
                gain = torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i])
                loss = (
                    -gain.mean()
                    + 0.5 * (v - returns[i]).square().mean()
                    - 0.01 * dist.entropy().mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
    return model.eval()
