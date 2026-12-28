"""Supervised behavior cloning from finite state/action examples."""

import math

import numpy as np

from .validation import check_mask


def imitate(
    game,
    observations,
    actions,
    *,
    action_mask=None,
    epochs=16,
    batch_size=128,
    learning_rate=0.003,
    seed=0,
    callback=None,
):
    """Fit a new inference policy. Callback receives epoch, model and train loss.

    Game supplies the dimensions and action type. No game methods are called.
    Normalize controls to [-1,1] and encode blocked discrete actions as True.
    """
    import torch
    from torch.nn import functional as F

    from .ppo import Policy
    from .sac import Actor

    if any(type(k) is not int or k < 1 for k in (epochs, batch_size)):
        raise ValueError("epochs and batch_size must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    x = np.asarray(observations, dtype=np.float32)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != game.features
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite observations of shape [examples, features]")
    n = len(x)
    y = np.asarray(actions)
    continuous = getattr(game, "continuous", False)
    if continuous:
        if (
            action_mask is not None
            or y.dtype.kind not in "fiu"
            or y.shape != (n, game.actions)
            or not np.isfinite(y).all()
            or (y < -1).any()
            or (y > 1).any()
        ):
            raise ValueError("expected unmasked continuous actions in [-1, 1]")
        y = y.astype(np.float32)
        mask = None
    else:
        if (
            y.shape != (n,)
            or y.dtype.kind not in "iu"
            or y.min() < 0
            or y.max() >= game.actions
        ):
            raise ValueError("expected one valid discrete action per example")
        y = y.astype(np.int64)
        blocked = check_mask(action_mask, n, game.actions)
        if blocked is not None and blocked[np.arange(n), y].any():
            raise ValueError("a demonstration chose a blocked action")
        mask = None if blocked is None else torch.from_numpy(blocked.copy())
    states = torch.from_numpy(x.copy())
    targets = torch.from_numpy(y)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = (Actor if continuous else Policy)(game.features, game.actions)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        total = 0.0
        model.train()
        for idx in torch.randperm(n).split(batch_size):
            if continuous:
                loss = F.mse_loss(model(states[idx]), targets[idx])
            else:
                logits, _ = model(states[idx])
                if mask is not None:
                    logits = logits.masked_fill(mask[idx], -torch.inf)
                loss = F.cross_entropy(logits, targets[idx])
            if not torch.isfinite(loss):
                raise ValueError(
                    "non-finite cloning loss. Check observations and learning rate."
                )
            total += float(loss.detach()) * len(idx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if callback is not None:
            callback(epoch, model.eval(), total / n)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("non-finite policy. Reduce the learning rate.")
    return model.eval()
