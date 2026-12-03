"""Train and evaluate a two-robot action selector for Team 3."""

import os
import sys
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))

import json
import math
from itertools import product

import numpy as np

from grid2v2.actions import MOVE_DELTA, STAY
from grid2v2.env import CREASE, MAX_STEPS, MIN_PASS
from grid2v2.physics import Ball, step_ball
from teams import team3

TIER = team3.TIER
BASE = (None, None)
OVERRIDE_INTERVAL = 3


def board(obs, index):
    own = (obs["self"], obs["mate"])[::1 if index == 0 else -1]
    return np.concatenate(
        (*own, *obs["opponents"], obs["ball"], obs["score"], obs["t"])
    )


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def flight(rink, start, kick, occupied, next_occupied):
    ball = Ball.at_cell(*start)
    ball.kick(*kick)
    event = step_ball(rink, ball, occupied).event
    while event is None and ball.moving:
        event = step_ball(rink, ball, next_occupied).event
    return event, (ball.cx, ball.cy)


def proposals(state, rink, adapter):
    robots = state[:16].reshape(4, 4)
    cells = [tuple(map(int, row[:2])) for row in robots]
    owner = next((i for i, row in enumerate(robots) if row[2]), None)
    moves = [[(None, None)], [(None, None)]]

    for i, (x, y) in enumerate(cells[:2]):
        if robots[i, 3]:
            continue
        for move, (dx, dy) in MOVE_DELTA.items():
            target = x + dx, y + dy
            if not rink.inside(*target):
                continue
            if target[0] >= rink.width - CREASE and target[1] in rink.goal_rows:
                continue
            tackle = owner in (2, 3) and target == cells[owner]
            if move != STAY and target in cells and not tackle:
                continue
            moves[i].append((adapter.encode_move(move), target))

    pairs = [
        (a, b) for (a, x), (b, y) in product(*moves)
        if x is None or y is None or x != y
    ]
    leads = []
    if owner not in (0, 1) or robots[owner, 3]:
        return pairs, leads

    carrier, receiver = owner, 1 - owner
    start, mate = cells[carrier], cells[receiver]
    foes = {cell: "enemy" for cell in cells[2:]}
    using_mate = {**foes, mate: "mate"}
    first = using_mate if distance(start, mate) >= MIN_PASS else foes

    def aim(target):
        return math.atan2(target[1] - start[1], target[0] - start[0])

    def kick_at(angle, speed):
        action = adapter.encode_kick(angle, speed)
        return action, adapter.decode(action, True).kick

    ordinary = []
    goal_targets = [(rink.width - 0.5, y) for y in rink.goal_rows]
    for target in goal_targets + [mate]:
        expected = ("taken", "mate") if target == mate else ("goal", "right")
        for speed in (1.8, 2.2, 2.6, 3.0):
            action, kick = kick_at(aim(target), speed)
            event, _ = flight(rink, start, kick, first, using_mate)
            if event == expected:
                ordinary.append(action)
                break

    spaces = []
    for angle in (-1.2, -0.65, 0.0, 0.65, 1.2):
        for speed in (2.2, 3.0):
            action, kick = kick_at(angle, speed)
            event, target = flight(rink, start, kick, first, using_mate)
            if event is None and target[0] > start[0]:
                gap = min(distance(target, e) for e in foes)
                recovery = min(distance(target, start), distance(target, mate))
                spaces.append((gap - recovery + 0.5 * (target[0] - start[0]), action))
    if spaces:
        ordinary.append(max(spaces, key=lambda item: item[0])[1])

    def join(kick, support):
        return (kick, support) if carrier == 0 else (support, kick)

    pairs.extend(
        join(kick, move)
        for kick, (move, _) in product(ordinary, moves[receiver])
    )
    for move, target in moves[receiver]:
        if target is None or target == mate or distance(start, target) < MIN_PASS:
            continue
        for speed in (1.8, 2.2, 2.6, 3.0):
            action, kick = kick_at(aim(target), speed)
            ball = Ball.at_cell(*start)
            ball.kick(*kick)
            if step_ball(rink, ball, first).event is not None:
                continue
            if (ball.cx, ball.cy) != target:
                event = step_ball(rink, ball, {**foes, target: "mate"}).event
                if event != ("taken", "mate"):
                    continue
            leads.append(join(action, move))
            break
    return pairs, leads


def action_rows(pairs):
    rows = np.zeros((len(pairs), 10), dtype=np.float32)
    for row, pair in zip(rows, pairs):
        for offset, action in zip((0, 5), pair):
            if action is not None:
                row[offset] = 1.0
                row[offset + 1:offset + 5] = action
    return rows


def basis():
    rng = np.random.default_rng(8103)
    return (
        rng.normal(0, 0.65, (33, 128)).astype(np.float32),
        rng.uniform(-1, 1, 128).astype(np.float32),
    )


def features(state, rows, rink, projection):
    scaled = state.copy()
    scaled[[0, 4, 8, 12, 16]] /= rink.width - 1
    scaled[[1, 5, 9, 13, 17]] /= rink.height - 1
    scaled[[3, 7, 11, 15]] /= 3
    scaled[18:20] /= 3
    scaled[20:22] = np.clip(scaled[20:22] / 10, 0, 2)
    scaled[22] /= MAX_STEPS

    data = np.column_stack((np.broadcast_to(scaled, (len(rows), 23)), rows))
    matrix, bias = projection
    mapped = np.column_stack((rows, np.tanh(data @ matrix + bias)))
    return mapped - mapped[0]


class JointPlayer:
    def __init__(self, base, index, model, projection, margin, single):
        self.base, self.index = base, index
        self.model, self.projection = model, projection
        self.margin, self.single = margin, single
        self.adapter, self.rink = base.adapter, base.rink

    def reset(self):
        self.base.reset()
        self.choices = np.zeros(3, dtype=int)

    def act(self, obs):
        fallback = self.base.act(obs)
        if int(obs["t"][0]) % OVERRIDE_INTERVAL:
            return fallback

        state = board(obs, self.index)
        pairs, leads = proposals(state, self.rink, self.adapter)
        if self.single:
            pairs = [pair for pair in pairs if pair[0] is None or pair[1] is None]
        else:
            pairs.extend(leads)

        scores = features(state, action_rows(pairs), self.rink, self.projection) @ self.model
        best = int(np.argmax(scores))
        if scores[best] <= self.margin:
            best = 0
        pair = pairs[best]
        self.choices[sum(action is not None for action in pair)] += 1
        return fallback if pair[self.index] is None else pair[self.index]


def build_team(side, ids, env, model, margin, single=False):
    if TIER != "box":
        raise ValueError("The joint controller requires the Box version of Team 3.")
    bases = team3.make_team(side, ids, env)
    projection = basis()
    for array in (model, *projection):
        array.setflags(write=False)
    return {
        agent: JointPlayer(bases[agent], index, model, projection, margin, single)
        for index, agent in enumerate(ids)
    }


def make_team(side, ids, env):
    path = Path(__file__).with_name("policy.json")
    policy = json.loads(path.read_text(encoding="utf-8"))
    model = np.asarray(policy["weights"], dtype=np.float32)
    return build_team(side, ids, env, model, policy["margin"])


