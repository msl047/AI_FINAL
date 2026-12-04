"""Train a shared MAPPO actor for both Team 3.1 robots."""

import os
import sys
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))

import json

import numpy as np

from grid2v2.features import flatten
from . import team3_1 as foundation

TIER = foundation.TIER
INTERVAL = 3
OPTIONS = 16
OBS_SIZE = 24
FALLBACK_BIAS = 0.8


def observation(obs, index, rink):
    features = flatten(obs, rink.width, rink.height)
    features[20:22] = np.clip(features[20:22], 0, 4)
    return np.append(features, np.float32(index))


def menu(obs, index, rink, adapter, fallback):
    board = foundation.board(obs, index)
    pairs, leads = foundation.proposals(board, rink, adapter)
    options = [fallback]
    seen = {tuple(fallback)}

    for pair in (*pairs, *leads):
        action = pair[index]
        if action is not None and tuple(action) not in seen:
            options.append(action)
            seen.add(tuple(action))

    if len(options) > OPTIONS:
        raise ValueError("Action menu exceeded its fixed capacity.")

    rows = np.zeros((OPTIONS, 5), dtype=np.float32)
    rows[:len(options), 1:] = options
    rows[0, 0] = 1.0
    mask = np.arange(OPTIONS) < len(options)
    return rows, mask


def actor_scores(obs, actions, weights):
    w1, b1, w2, b2 = weights
    expanded = np.broadcast_to(obs[..., None, :], (*actions.shape[:-1], OBS_SIZE))
    x = np.concatenate((expanded, actions), axis=-1)
    hidden = np.tanh(x @ w1.T + b1)
    return (hidden @ w2.T + b2)[..., 0] + FALLBACK_BIAS * actions[..., 0]


class Player:
    def __init__(self, base, index, weights):
        self.base, self.index, self.weights = base, index, weights

    def reset(self):
        self.base.reset()
        self.choices = self.overrides = 0

    def inputs(self, obs, fallback):
        rink, adapter = self.base.rink, self.base.adapter
        return (
            observation(obs, self.index, rink),
            *menu(obs, self.index, rink, adapter, fallback),
        )

    def act(self, obs):
        fallback = self.base.act(obs)
        if int(obs["t"][0]) % INTERVAL:
            return fallback

        state, actions, mask = self.inputs(obs, fallback)
        logits = actor_scores(state, actions, self.weights)
        choice = int(np.argmax(np.where(mask, logits, -np.inf)))
        self.choices += 1
        self.overrides += int(choice != 0)
        return actions[choice, 1:].copy()


def build_team(side, ids, env, weights):
    bases = foundation.make_team(side, ids, env)
    for array in weights:
        array.setflags(write=False)
    return {a: Player(bases[a], i, weights) for i, a in enumerate(ids)}


def make_team(side, ids, env):
    policy = Path(__file__).with_name("policy.json")
    weights = tuple(
        np.asarray(w, dtype=np.float32)
        for w in json.loads(policy.read_text(encoding="utf-8"))["actor"]
    )
    return build_team(side, ids, env, weights)


