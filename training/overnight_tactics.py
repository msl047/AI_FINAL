"""Diagnose Team 3 concessions and evolve situational defending."""

import json
import math
import os
from pathlib import Path
import sys

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "arena"))

from grid2v2 import E, N, S, STAY, W
from grid2v2.actions import MOVE_DELTA
from grid2v2.agents import ScriptedAgent, manhattan
from grid2v2.physics import Ball, simulate
from teams import team3

TIER = team3.TIER
MODES = ("screen", "mark", "contain", "trap", "adaptive", "rest")
SPACE = (MODES, (6, 9, 12), (2, 3, 5), (0, 2, 4), (2, 3, 4))
NAMES = ("mode", "activate_x", "cover_depth", "last_defender_bias", "pressure_radius")
MOVES = (STAY, E, N, S, W)


class TacticalPlayer:
    def __init__(self, baseline, genes):
        self.base = baseline
        self.adapter, self.rink = baseline.adapter, baseline.rink
        self.script = ScriptedAgent(self.adapter, self.rink)
        self.mode, self.activate, self.depth, self.bias, self.radius = genes

    def reset(self):
        self.base.reset()
        self.last_ours = -100
        self.score = (0, 0)

    def go(self, me, target, occupied, allow=()):
        return self.adapter.encode_move(self.script._toward(me, target, occupied, allow=allow))

    def screen(self, threat):
        x = max(0, min(self.depth, threat[0] - 1))
        middle = (self.rink.height - 1) / 2
        y = round(middle + (threat[1] - middle) * (x + 0.5) / (threat[0] + 0.5))
        return x, y

    def cover(self, me, mate, carrier, receiver, occupied, mark):
        desired = self.screen(carrier)
        origins = [(carrier, 3)]
        if mark and receiver is not None:
            distance = manhattan(carrier, receiver)
            if 2 <= distance <= 6 and receiver[0] <= carrier[0] + 1:
                angle = math.atan2(receiver[1] - carrier[1], receiver[0] - carrier[0])
                event, *_ = simulate(self.rink, *carrier, angle, 3.0, {receiver: True})
                if event == ("taken", True):
                    origins.append((receiver, 2))
                    desired = self.screen(receiver)
        preferred = self.script._toward(me, desired, occupied)
        shots = []
        for origin, weight in origins:
            if origin[0] > 5:
                continue
            for fraction in (0.2, 0.5, 0.8):
                y = self.rink.goal_lo + fraction * (self.rink.goal_hi - self.rink.goal_lo)
                angle = math.atan2(y - origin[1], -0.5 - origin[0])
                if simulate(self.rink, *origin, angle, 3.0, {mate: "mate"})[0] == ("goal", "left"):
                    shots.append((origin, angle, weight))
        if not shots:
            return self.adapter.encode_move(preferred)

        def score(move):
            dx, dy = MOVE_DELTA[move]
            cell = me[0] + dx, me[1] + dy
            if not self.rink.inside(*cell) or cell in occupied or self.script.forbidden(cell):
                return (-1, -100, False)
            stops = sum(weight for origin, angle, weight in shots if
                        simulate(self.rink, *origin, angle, 3.0, {cell: True})[0] == ("taken", True))
            return stops, -manhattan(cell, desired), move == preferred

        return self.adapter.encode_move(max(MOVES, key=score))

    def act(self, obs):
        fallback = self.base.act(obs)
        me, have, mate, mate_has, opponents, occupied, _ = self.script._parse(obs)
        turn = int(obs["t"][0])
        score = tuple(obs["score"])
        if score != self.score:
            self.score = score
            self.last_ours = -100
            return fallback
        if have or mate_has:
            self.last_ours = turn
        if mate is None or not opponents or self.script.i_am_stunned:
            return fallback

        if self.mode == "rest":
            if not mate_has or mate[0] > self.activate or mate[0] <= 2:
                return fallback
            if min(manhattan(mate, cell) for cell, _ in opponents) > self.radius:
                return fallback
            side = 1 if me[1] >= mate[1] else -1
            y = min(self.rink.height - 1, max(0, mate[1] + 2 * side))
            return self.go(me, (max(0, mate[0] - 2), y), occupied)

        carrier = next((cell for cell, holds in opponents if holds), None)
        if carrier is None or carrier[0] > self.activate:
            return fallback
        receiver = next((cell for cell, holds in opponents if not holds), None)
        wall = min(carrier[1], self.rink.height - 1 - carrier[1]) <= 1
        close = max(manhattan(me, carrier), manhattan(mate, carrier)) <= self.radius + 2
        trap = wall and close and carrier[0] >= 4 and obs["mate"][3] < 0.5

        mode = self.mode
        if mode == "adaptive":
            if turn - self.last_ours <= 5 and carrier[0] > 3:
                mode = "contain"
            elif trap:
                mode = "trap"
            elif receiver is not None and receiver[0] <= carrier[0] + 1:
                mode = "mark"
            else:
                mode = "screen"
        if mode == "trap" and not trap:
            return fallback

        index = self.base.index
        mine = (manhattan(me, carrier) + self.bias * (me[0] < carrier[0] <= mate[0]), index)
        theirs = (manhattan(mate, carrier) + self.bias * (mate[0] < carrier[0] <= me[0])
                  + 20 * (obs["mate"][3] > 0.5), 1 - index)
        if mine < theirs:
            if mode == "contain" and carrier[0] > 3 and manhattan(me, carrier) > 1:
                return self.go(me, (carrier[0] - 1, carrier[1]), occupied)
            return self.go(me, carrier, occupied, allow=(carrier,))

        if mode == "trap":
            inward = 1 if carrier[1] < self.rink.height // 2 else -1
            return self.go(me, (carrier[0] - 1, carrier[1] + inward), occupied)
        return self.cover(me, mate, carrier, receiver, occupied, mode == "mark")


def build_team(side, ids, env, genes):
    original = team3.make_team(side, ids, env)
    return {a: TacticalPlayer(original[a], genes) for a in ids}


def make_team(side, ids, env):
    path = Path(__file__).with_name("policy.json")
    genes = tuple(json.loads(path.read_text(encoding="utf-8"))["genes"])
    if len(genes) != len(SPACE) or any(g not in choices for g, choices in zip(genes, SPACE)):
        raise ValueError("Invalid tactical policy")
    return build_team(side, ids, env, genes)


# TRAINING ONLY

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import random
import time
from types import ModuleType
from unittest.mock import patch

from grid2v2 import match
from overnight_teamplay import opponent, save

HARD = ("two_field_box", "two_field_fine", "territory", "p05414", "teams.team3")
FINAL = HARD + ("baselines.learned", "baselines.scripted_box", "baselines.scripted")
# Each start gives possession to the opponent or to our field player.
STARTS = (
    ("counter", ((9, 4), (11, 6), (6, 5), (8, 6)), 2),
    ("counter", ((7, 2), (8, 6), (5, 3), (6, 5)), 2),
    ("open_cover", ((6, 4), (7, 6), (4, 5), (5, 7)), 2),
    ("open_cover", ((5, 2), (8, 5), (4, 2), (4, 5)), 2),
    ("outlet", ((6, 4), (3, 6), (6, 5), (3, 4)), 2),
    ("outlet", ((4, 3), (6, 2), (5, 1), (3, 3)), 2),
    ("pressured_ball", ((5, 3), (7, 6), (6, 3), (8, 5)), 0),
    ("pressured_ball", ((8, 1), (10, 4), (9, 1), (8, 3)), 0),
)


def team_module(key):
    if key is None:
        return team3
    if isinstance(key, str):
        return opponent(key)
    result = ModuleType("team3_tactics")
    result.TIER = TIER
    result.make_team = lambda side, ids, env: build_team(side, ids, env, key)
    return result


def watch_concessions(env, side, other, records):
    original = env.step
    last_us = last_pass = -100
    last_kick = None
    pass_source = None
    friendly = env.members[side]

    def step(actions):
        nonlocal last_us, last_pass, last_kick, pass_source
        holder = env.holder
        before = dict(env.pos)
        if holder in friendly:
            last_us = env.t
            last_pass = -100
        result = original(actions)
        for event in env.events:
            if event[0] == "kick":
                kicker = event[1]
                pass_source = kicker
                if env.team[kicker] == other:
                    x, _ = before[kicker]
                    open_cover = all(
                        before[a][0] >= x if side == "red" else before[a][0] <= x
                        for a in friendly
                    )
                    last_kick = (env.t, kicker, open_cover)
            elif event[0] in ("pickup", "intercept", "tackle"):
                player = event[1]
                if (event[0] != "tackle" and pass_source is not None
                        and pass_source != player and env.team[pass_source] == env.team[player] == other):
                    last_pass = env.t
                pass_source = None
            elif event[0] == "goal" and event[1] == other:
                flags = []
                if env.t - last_us <= 8:
                    flags.append("counter")
                if (last_kick and env.t - last_kick[0] <= 3
                        and last_kick[1] == event[2] and last_kick[2]):
                    flags.append("open_cover")
                if env.t - last_pass <= 6:
                    flags.append("outlet")
                records.append({"turn": env.t, "flags": flags or ["other"]})
            elif event[0] == "kickoff":
                last_us = last_pass = -100
                last_kick = pass_source = None
        return result

    env.step = step


def game(task):
    genes, case = task
    rival, seed, swap, scene, steps, diagnostic = case
    side, other = ("blue", "red") if swap else ("red", "blue")
    records = []
    original = match.make_env

    def make_env(*args, **kwargs):
        env = original(*args, **kwargs)
        if diagnostic:
            watch_concessions(env, side, other, records)
        if scene is not None:
            reset = env.reset

            def reset_scene(seed=None, options=None):
                _, info = reset(seed=seed, options=options)
                _, cells, holder = STARTS[scene]
                ids = env.members[side] + env.members[other]
                env.pos = {a: (x if side == "red" else env.rink.width - 1 - x,
                               y if seed % 2 else env.rink.height - 1 - y)
                           for a, (x, y) in zip(ids, cells)}
                env.holder = ids[holder]
                env.ball = Ball.at_cell(*env.pos[env.holder])
                return {a: env.observe(a) for a in env.agents}, info

            env.reset = reset_scene
        return env

    with patch.object(match, "make_env", make_env):
        result = match.play(team_module(genes), team_module(rival), seed=seed, swap=swap,
                            env_kwargs={"max_steps": steps})
    gf, ga = result["score"][side], result["score"][other]
    forfeiter = result["forfeit"][0] if result["forfeit"] else None
    return genes, rival, {
        "games": 1, "wins": int(gf > ga), "draws": int(gf == ga), "losses": int(gf < ga),
        "points": 3 * int(gf > ga) + int(gf == ga), "gf": gf, "ga": ga,
        "strikes": result["strikes"][side],
        "forfeits": int(forfeiter == side), "rival_forfeits": int(forfeiter == other),
    }, {"seed": seed, "side": side, "gf": gf, "ga": ga, "concessions": records}


def deck(rivals, seed, count, steps, diagnostic=False):
    return [(rival, seed + 100 * i + j, swap, None, steps, diagnostic)
            for i, rival in enumerate(rivals) for j in range(count) for swap in (False, True)]


def evaluate(pool, genes, cases, records=None):
    keys = list(dict.fromkeys([None, *genes]))
    totals = {key: Counter() for key in keys}
    per_rival = {key: {} for key in keys}
    jobs = ((key, case) for case in cases for key in keys)
    for key, rival, row, details in pool.map(game, jobs, chunksize=2):
        totals[key].update(row)
        per_rival[key].setdefault(rival, Counter()).update(row)
        if records is not None:
            records.append({"policy": "team3" if key is None else "challenger",
                            "opponent": rival, "seed": details["seed"], "side": details["side"],
                            **row})
    return totals, per_rival


def diagnose(pool, rivals, seed, count, steps):
    cases = deck(rivals, seed, count, steps, diagnostic=True)
    flags, examples = Counter(), []
    rivals_report = {r: {"results": Counter(), "loss_flags": Counter()} for r in rivals}
    for _, rival, row, details in pool.map(game, ((None, c) for c in cases), chunksize=2):
        entry = rivals_report[rival]
        entry["results"].update(row)
        if row["losses"] and not row["forfeits"] and not row["rival_forfeits"]:
            labels = [label for goal in details["concessions"] for label in goal["flags"]]
            flags.update(labels)
            entry["loss_flags"].update(labels)
            examples.append({"opponent": rival, **details})
    examples.sort(key=lambda item: len(item["concessions"]), reverse=True)
    return {"flags_in_losses": flags, "rivals": rivals_report, "examples": examples[:12]}


def compared(row, base):
    return {**row, "delta_points": row["points"] - base["points"],
            "delta_gd": row["gf"] - row["ga"] - base["gf"] + base["ga"]}


def rank(row, search=False):
    n = row["games"] + 20 if search else 1
    return (-row["forfeits"] / n, row["delta_points"] / n,
            row["delta_gd"] / n, -row["strikes"] / n)


def propose(rng, archive, progress, per_mode):
    keys = []
    for mode in MODES:
        leaders = sorted((g for g in archive if g[0] == mode),
                         key=lambda g: rank(archive[g], search=True), reverse=True)[:5]
        keys.extend(leaders[:1])
        for _ in range(per_mode):
            values = [mode, *(rng.choice(options) for options in SPACE[1:])]
            if leaders and rng.random() < 0.25 + 0.5 * progress:
                values = list(rng.choice(leaders))
                for i in rng.sample(range(1, len(values)), rng.choice((1, 2))):
                    values[i] = rng.choice([v for v in SPACE[i] if v != values[i]])
            if mode == "rest":
                values[2:4] = (2, 0)
            elif mode == "trap":
                values[2] = 2
            elif mode != "adaptive":
                values[4] = 2
            keys.append(tuple(values))
    return list(dict.fromkeys(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--final-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=462381)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-play", action="store_true")
    parser.add_argument("--replay", choices=FINAL)
    parser.add_argument("--blue", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.replay:
        if args.log is None or args.seed < 0:
            parser.error("Replay needs --log and a nonnegative seed.")
        print(match.play(team3, opponent(args.replay), seed=args.seed, swap=args.blue, log=args.log))
        return
    if (args.out is None or not math.isfinite(args.hours) or args.hours <= 0 or args.seed < 0
            or not 1 <= args.workers <= 61 or not 1 <= args.final_workers <= 61):
        parser.error("Set --out, a positive duration, a nonnegative seed and 1-61 workers.")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.json"
    config = {"hours": args.hours, "seed": args.seed,
              "smoke": args.smoke_test, "self_play": args.self_play}
    state = {"config": config, "round": 0, "seconds": 0, "screened": 0,
             "archive": [], "snapshots": []}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["config"] != config:
            parser.error("Use the original hours, seed, smoke and self-play settings when resuming.")
        if (out / "summary.json").exists():
            print(f"Finished. See {out / 'summary.json'}")
            return
    elif any(out.iterdir()):
        parser.error("Use an empty folder for a new run.")
    else:
        save(checkpoint, state)

    archive = {tuple(g): Counter(r) for g, r in state["archive"]}
    past = [tuple(g) for g in state["snapshots"]]
    began, previous = time.monotonic(), state["seconds"]

    def elapsed():
        return previous + time.monotonic() - began

    def checkpoint_now():
        state.update(seconds=elapsed(), archive=list(archive.items()), snapshots=past)
        save(checkpoint, state)

    smoke = args.smoke_test
    steps = 100 if smoke else 600
    rivals = HARD[:2] if smoke else HARD
    final_rivals = FINAL[:2] if smoke else FINAL
    budget = args.hours * 3600
    print(f"Results: {out} | {args.workers} search workers", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        diagnostic_path = out / "diagnostic.json"
        if diagnostic_path.exists():
            diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        else:
            diagnostic = diagnose(pool, rivals, args.seed + 40_000_000, 2 if smoke else 24, steps)
            save(diagnostic_path, diagnostic)
            checkpoint_now()
        flags = diagnostic["flags_in_losses"]
        top_flag = max(("counter", "open_cover", "outlet"), key=lambda k: flags.get(k, 0))
        focus = {"counter": ("counter", "pressured_ball"),
                 "open_cover": ("open_cover",), "outlet": ("outlet",)}[top_flag]
        bias_scenes = [i for i, (label, _, _) in enumerate(STARTS) if label in focus]
        print(f"Concessions in losses: {flags}", flush=True)

        while not state.get("search_done") and (
            state["round"] == 0 or (not smoke and elapsed() < budget * 0.96)
        ):
            round_no = state["round"]
            seed = args.seed + 1_001 * round_no
            rng = random.Random(seed)
            progress = min(1, elapsed() / budget)
            candidates = propose(rng, archive, progress, 1 if smoke else 5)
            starts = list(range(len(STARTS))) + rng.choices(bias_scenes, k=2)
            cases = [(rivals[(seed + i) % len(rivals)], seed + i, swap, scene, 30, False)
                     for i, scene in enumerate(starts) for swap in (False, True)]
            rows, _ = evaluate(pool, candidates, cases)
            finalists = [max((g for g in candidates if g[0] == mode),
                             key=lambda g: rank(compared(rows[g], rows[None])))
                         for mode in MODES]
            if not smoke:
                finalists += rng.sample(candidates, 3)
                finalists += sorted(archive, key=lambda g: rank(archive[g], search=True),
                                    reverse=True)[:3]
            cases = deck(rivals, seed, 1 if smoke else 2, steps)
            if args.self_play and past and progress >= 0.25:
                cases += deck(rng.sample(past, min(2, len(past))), seed + 700, 1, steps)
            full, _ = evaluate(pool, finalists, cases)
            for genes in dict.fromkeys(finalists):
                archive.setdefault(genes, Counter()).update(compared(full[genes], full[None]))
            leader = max(archive, key=lambda g: rank(archive[g], search=True))
            if args.self_play and round_no % 25 == 0 and leader not in past:
                past.append(leader)
                past[:] = past[-6:]
            state.update(round=round_no + 1, screened=state["screened"] + len(candidates))
            checkpoint_now()
            print(f"Round {state['round']} | {elapsed() / 3600:.2f} h | "
                  f"{state['screened']} screened | {leader[0]} leads | {len(past)} snapshots",
                  flush=True)

    state["search_done"] = True
    checkpoint_now()
    final_workers = min(args.workers, args.final_workers)
    print(f"Evaluating with {final_workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=final_workers) as pool:
        qualification_path = out / "qualification.json"
        if qualification_path.exists():
            qualified = json.loads(qualification_path.read_text(encoding="utf-8"))
        else:
            ordered = sorted(archive, key=lambda g: rank(archive[g], search=True), reverse=True)
            qualified_genes = list(dict.fromkeys(ordered[:3] + [
                next(g for g in ordered if g[0] == mode) for mode in MODES
            ]))
            rows, _ = evaluate(pool, qualified_genes, deck(
                final_rivals, args.seed + 800_000_000, 1 if smoke else 6, steps))
            qualified = [{"genes": g, **compared(rows[g], rows[None])} for g in qualified_genes]
            qualified.sort(key=rank, reverse=True)
            save(qualification_path, qualified)
            checkpoint_now()

        genes = tuple(qualified[0]["genes"])
        policy = {"genes": genes, "settings": dict(zip(NAMES, genes))}
        save(out / "finalist_policy.json", policy)
        blocks = []
        for block in range(2):
            path = out / f"holdout_{block + 1}.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))
            else:
                cases = deck(final_rivals, args.seed + 900_000_000 + block * 10_000,
                             1 if smoke else 24, steps)
                print(f"Holdout {block + 1}: {len(cases)} paired cases", flush=True)
                records = []
                rows, per_rival = evaluate(pool, [genes], cases, records)
                save(out / f"holdout_{block + 1}_matches.json", records)
                report = {"team3": rows[None], "challenger": compared(rows[genes], rows[None]),
                          "opponents": {r: compared(per_rival[genes][r], per_rival[None][r])
                                        for r in final_rivals}}
                save(path, report)
                checkpoint_now()
            blocks.append(report)
            print(f"Holdout {block + 1}: {report['challenger']['delta_points']:+d} points, "
                  f"{report['challenger']['strikes']} strikes", flush=True)

    gains = [b["challenger"]["delta_points"] for b in blocks]
    hard_gains = [sum(b["opponents"][r]["delta_points"] for b in blocks) for r in rivals]
    clean = all(b["challenger"]["strikes"] <= b["team3"]["strikes"]
                and b["challenger"]["forfeits"] == 0
                and b["challenger"]["rival_forfeits"] <= b["team3"]["rival_forfeits"]
                for b in blocks)
    scripted_sweep = None if smoke else all(
        b["opponents"]["baselines.scripted"]["losses"] == 0
        and b["opponents"]["baselines.scripted"]["draws"] == 0 for b in blocks
    )
    promote = (not smoke and clean and scripted_sweep and min(gains) >= 0
               and sum(gains) > 0 and sum(hard_gains) > 0
               and sum(g > 0 for g in hard_gains) >= 2)
    if promote:
        folder = out / "team3_tactics"
        folder.mkdir(exist_ok=True)
        source = Path(__file__).read_text(encoding="utf-8-sig")
        (folder / "__init__.py").write_text(source.split("\n# TRAINING ONLY\n", 1)[0] + "\n",
                                             encoding="utf-8")
        save(folder / "policy.json", policy)
    save(out / "summary.json", {"config": config, "hours": elapsed() / 3600,
         "rounds": state["round"], "screened": state["screened"], "focus": focus,
         "finalist": policy, "recommended": promote, "scripted_sweep": scripted_sweep,
         "hard_gains": dict(zip(rivals, hard_gains)), "blocks": blocks})
    print("Smoke test complete." if smoke else "Recommend challenger." if promote else "Keep Team 3.",
          flush=True)


if __name__ == "__main__":
    main()