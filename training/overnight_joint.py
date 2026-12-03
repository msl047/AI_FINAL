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


# TRAINING ONLY
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import cache
from random import Random
from time import monotonic
from types import ModuleType

from grid2v2.match import make_env, play
from overnight_teamplay import opponent, save

ROOT = Path(__file__).resolve().parents[1]
TRAIN = (
    "teams.team3", "baselines.learned", "p05414", "territory",
    "baselines.scripted", "baselines.scripted_box", "escape",
)
TEST = (*TRAIN, "teams.team2_chip")
MARGINS = (0.06, 0.12, 0.24)

# Robot positions in the training team's frame, followed by the carrier index.
SCENES = (
    (((7, 4), (10, 6), (8, 4), (12, 5)), 0),
    (((15, 6), (13, 3), (16, 5), (18, 6)), 0),
    (((6, 5), (3, 4), (5, 5), (7, 7)), 2),
    (((6, 4), (9, 6), (7, 7), (11, 4)), None),
)


@cache
def rival(name):
    if name != "escape":
        return opponent(name)

    from overnight_escape import build_team as escape_team

    path = ROOT / "data/team3_escape_8h/finalist_policy.json"
    genes = tuple(json.loads(path.read_text(encoding="utf-8"))["genes"])
    module = ModuleType("escape")
    module.TIER = TIER
    module.make_team = lambda side, ids, env: escape_team(side, ids, env, genes)
    return module


def match_sides(swap):
    return ("blue", "red") if swap else ("red", "blue")


def start_scene(env, ids, side, scene):
    cells, owner = scene
    for agent, (x, y) in zip(ids, cells):
        env.pos[agent] = (env.rink.width - 1 - x if side == "blue" else x, y)
    env.holder = None if owner is None else ids[owner]
    ball_cell = (8, 5) if env.holder is None else env.pos[env.holder]
    if env.holder is None and side == "blue":
        ball_cell = env.rink.width - 1 - ball_cell[0], ball_cell[1]
    env.ball = Ball.at_cell(*ball_cell)
    env.last_kicker = None


def get_actions(env, bots, obs):
    return {a: bots[a].act(obs[a]) for a in env.agents}


def branch(snapshot, ids, pair, seed, horizon):
    env, bots = deepcopy(snapshot)
    env.rng = np.random.default_rng(seed)
    side, other = env.team[ids[0]], env.team[ids[2]]
    score = env.score[side] - env.score[other]
    obs = {a: env.observe(a) for a in env.agents}

    for step in range(horizon):
        actions = get_actions(env, bots, obs)
        if step == 0:
            original = np.stack([actions[a] for a in ids[:2]])
            actions.update({a: action for a, action in zip(ids, pair) if action is not None})
        obs, _, _, _, _ = env.step(actions)
        if not env.agents:
            break

    possession = 0.0
    if env.holder is not None and env.agents:
        x = env.ball.cx if side == "red" else env.rink.width - 1 - env.ball.cx
        progress = x / (env.rink.width - 1)
        possession = (
            0.10 + 0.08 * progress if env.holder in ids[:2]
            else -0.18 + 0.08 * progress
        )
    return env.score[side] - env.score[other] - score + possession, original


def collect(job):
    name, seed, swap, scene, horizon, repeats = job
    rng = Random(seed)
    side, other = match_sides(swap)
    modules = {side: team3, other: rival(name)}
    env = make_env(modules["red"], modules["blue"])
    env.reset(seed=seed)
    ids = env.members[side] + env.members[other]

    bots = {}
    for color, module in modules.items():
        bots.update(module.make_team(color, env.members[color], env))
    for agent in bots.values():
        agent.reset()
    if scene is not None:
        start_scene(env, ids, side, SCENES[scene])

    obs = {a: env.observe(a) for a in env.agents}
    records = []
    first = 0 if scene is not None else rng.randrange(12, 100)
    first -= first % OVERRIDE_INTERVAL
    targets = (first, first + OVERRIDE_INTERVAL * rng.randrange(8, 20))
    projection = basis()

    for step in range(targets[-1] + 1):
        if step in targets:
            state = board(obs[ids[0]], 0)
            if not np.array_equal(state, board(obs[ids[1]], 1)):
                raise RuntimeError("Teammates disagree about the canonical observation.")

            pairs, leads = proposals(state, env.rink, env.adapters[ids[0]])
            singles = [p for p in pairs[1:] if p[0] is None or p[1] is None]
            doubles = [p for p in pairs[1:] if p[0] is not None and p[1] is not None]
            chosen = [BASE]
            for group, count in ((singles, 4), (doubles, 6), (leads, 3)):
                chosen.extend(rng.sample(group, min(count, len(group))))

            rows = action_rows(chosen)
            seeds = [rng.randrange(2**32) for _ in range(repeats)]
            results = [
                [branch((env, bots), ids, pair, s, horizon) for s in seeds]
                for pair in chosen
            ]
            means = np.array(
                [np.mean([value for value, _ in group]) for group in results],
                dtype=np.float32,
            )
            records.append((
                state, rows, means - means[0], results[0][0][1],
                features(state, rows, env.rink, projection),
            ))

        obs, _, _, _, _ = env.step(get_actions(env, bots, obs))

    return records


def evaluate_game(job):
    mode, model, margin, name, seed, swap, steps = job
    side, other = match_sides(swap)
    players = {}
    own = team3

    if mode != "team3":
        own = ModuleType(mode)
        own.TIER = TIER

        def make(color, ids, env):
            players.update(build_team(color, ids, env, model, margin, mode == "single"))
            return players

        own.make_team = make

    result = play(own, rival(name), seed=seed, swap=swap, env_kwargs={"max_steps": steps})
    gf, ga = result["score"][side], result["score"][other]
    return {
        "mode": mode, "margin": margin, "rival": name, "seed": seed, "swap": swap,
        "gf": gf, "ga": ga, "strikes": result["strikes"][side],
        "forfeit": bool(result["forfeit"] and result["forfeit"][0] == side),
        "max_ms": result["slowest_act_ms"][side],
        "choices": next(iter(players.values())).choices.tolist() if players else [0, 0, 0],
    }


def evaluate(pool, variants, names, start, count, steps):
    cases = product(variants, names, range(start, start + count), (False, True))
    jobs = (
        (mode, model, margin, name, seed, swap, steps)
        for (mode, model, margin), name, seed, swap in cases
    )
    return list(pool.map(evaluate_game, jobs, chunksize=2))


def summarize(rows):
    wins = sum(r["gf"] > r["ga"] for r in rows)
    draws = sum(r["gf"] == r["ga"] for r in rows)
    return {
        "w": wins, "d": draws, "l": len(rows) - wins - draws,
        "points": 3 * wins + draws,
        "gf": sum(r["gf"] for r in rows),
        "ga": sum(r["ga"] for r in rows),
        "strikes": sum(r["strikes"] for r in rows),
        "forfeits": sum(r["forfeit"] for r in rows),
        "max_ms": max(r["max_ms"] for r in rows),
        "double_override_ticks": sum(r["choices"][2] for r in rows),
    }


def npz_save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)


def train(pool, out, args, names):
    path = out / "checkpoint.npz"
    if path.exists():
        with np.load(path) as old:
            gram, rhs = old["gram"], old["rhs"]
            batches, seconds = int(old["batches"]), float(old["seconds"])
    else:
        gram, rhs = 4 * np.eye(138), np.zeros(138)
        batches, seconds = 0, 0.0

    start = monotonic()
    while batches < 1 or seconds + monotonic() - start < 0.94 * args.hours * 3600:
        size = args.workers if args.smoke_test else max(16, 2 * args.workers)
        jobs = [
            (
                names[(batches + i) % len(names)],
                500000 + 10000 * batches + i,
                bool(i % 2),
                (batches + i // 3) % len(SCENES) if i % 3 == 0 else None,
                8 if args.smoke_test else 24,
                1 if args.smoke_test else 3,
            )
            for i in range(size)
        ]
        records = [r for group in pool.map(collect, jobs) for r in group]
        states, rows, targets, fallback, matrices = zip(*records)
        x = np.concatenate(matrices).astype(np.float64)
        y = np.concatenate(targets)
        gram += x.T @ x
        rhs += x.T @ y
        batches += 1

        npz_save(
            out / f"rollouts_{batches:05}.npz",
            boards=np.stack(states),
            offsets=np.cumsum([0, *(len(row) for row in rows)]),
            actions=np.concatenate(rows),
            returns=y,
            fallback=np.stack(fallback),
        )
        elapsed = seconds + monotonic() - start
        npz_save(path, gram=gram, rhs=rhs, batches=batches, seconds=elapsed)
        print(f"Batch {batches} | {len(records)} boards, {len(y)} pairs | {elapsed / 60:.1f} active min")
        if args.smoke_test:
            break

    return np.linalg.solve(gram, rhs).astype(np.float32)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--final-workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.hours <= 0 or min(args.workers, args.final_workers) < 1:
        parser.error("Hours and worker counts must be positive.")
    if args.smoke_test and (args.out / "checkpoint.npz").exists():
        parser.error("Use a fresh output directory for a smoke test.")

    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "config.json"
    escape = (ROOT / "data/team3_escape_8h/finalist_policy.json").is_file()
    names = tuple(n for n in TRAIN if n != "escape" or escape)
    test = tuple(n for n in TEST if n != "escape" or escape)
    settings = {"smoke_test": args.smoke_test, "train": list(names), "test": list(test)}

    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != settings:
        parser.error("The experiment settings changed. Use a fresh output directory.")
    save(config, settings)

    print(f"Results folder: {args.out.resolve()}")
    if not escape:
        print("Escape finalist unavailable. Using the remaining opponents.")
    if (args.out / "report.json").exists():
        print("This run already finished. See report.json.")
        return

    print(f"Collecting paired rollouts with {args.workers} workers.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        model = train(pool, args.out, args, names)

    steps = 60 if args.smoke_test else MAX_STEPS
    count = 1 if args.smoke_test else 12
    if args.smoke_test:
        test = ("baselines.scripted", "baselines.learned")

    with ProcessPoolExecutor(max_workers=args.final_workers) as pool:
        print("Calibrating override margins on separate seeds.")
        variants = [
            (mode, model, margin)
            for mode in ("joint", "single")
            for margin in MARGINS
        ]
        calibration = evaluate(pool, variants, test, 20000, 1 if args.smoke_test else 4, steps)

        selected = {}
        for mode in ("joint", "single"):
            def rank(margin):
                row = summarize([
                    r for r in calibration if r["mode"] == mode and r["margin"] == margin
                ])
                return -row["forfeits"], -row["strikes"], row["points"], row["gf"] - row["ga"], margin

            selected[mode] = max(MARGINS, key=rank)

        variants = [
            ("team3", None, 0.0),
            *((mode, model, margin) for mode, margin in selected.items()),
        ]
        blocks = []
        raw = []
        for start in (31000, 41000):
            print(f"Evaluating holdout block starting at seed {start}.")
            rows = evaluate(pool, variants, test, start, count, steps)
            raw.append(rows)
            blocks.append({
                mode: summarize([r for r in rows if r["mode"] == mode])
                for mode, _, _ in variants
            })

        scripted = {
            mode: summarize([
                r for r in raw[0] + raw[1]
                if r["mode"] == mode and r["rival"] == "baselines.scripted"
            ])
            for mode, _, _ in variants
        }
        promote = not args.smoke_test and all(
            b["joint"]["points"] > max(b["team3"]["points"], b["single"]["points"])
            and b["joint"]["strikes"] == b["joint"]["forfeits"] == 0
            for b in blocks
        ) and scripted["joint"]["points"] >= scripted["team3"]["points"]

    save(args.out / "matches.json", {"calibration": calibration, "holdouts": raw})
    candidate = args.out / "candidate"
    candidate.mkdir(exist_ok=True)
    runtime = Path(__file__).read_text(encoding="utf-8-sig").split("# TRAINING ONLY", 1)[0]
    (candidate / "__init__.py").write_text(runtime, encoding="utf-8")
    save(candidate / "policy.json", {"margin": selected["joint"], "weights": model.tolist()})
    save(args.out / "report.json", {
        "recommendation": "Promote joint controller" if promote else "Keep Team 3",
        "smoke_test": args.smoke_test,
        "margins": selected,
        "blocks": blocks,
        "scripted": scripted,
    })

    for index, block in enumerate(blocks, 1):
        for mode, row in block.items():
            print(
                f"Block {index} {mode}: {row['w']}-{row['d']}-{row['l']} W-D-L, "
                f"{row['gf']}-{row['ga']} goals, {row['strikes']} strikes, "
                f"{row['max_ms']} ms max, {row['double_override_ticks']} two-action ticks"
            )
    print("Promote joint controller." if promote else "Keep Team 3.")


if __name__ == "__main__":
    main()