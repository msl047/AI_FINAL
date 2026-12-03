"""Train a pressure-escape policy on top of Team 3."""

import json
import math
import os
from pathlib import Path
import sys

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "arena"))

from grid2v2 import E, N, S, STAY, W
from grid2v2.actions import MOVE_DELTA
from grid2v2.agents import ScriptedAgent, manhattan
from grid2v2.physics import Ball, simulate, step_ball
from teams import team3

TIER = team3.TIER
MODES = ("wide", "direct", "lead", "lead_only", "bank")
SPACE = (MODES, (1, 2, 3), (0, 1, 2), (2, 3, 4), (0, 1, 2), (2, 3, 4), (2, 4, 6))
NAMES = ("mode", "pressure", "stall", "receiver_gap",
         "max_retreat", "preserve_gain", "cooldown")
MOVES = (STAY, N, S, E, W)


def step_cell(cell, move):
    dx, dy = MOVE_DELTA[move]
    return cell[0] + dx, cell[1] + dy


class EscapePlayer:
    def __init__(self, base, genes):
        self.base = base
        self.adapter, self.rink = base.adapter, base.rink
        self.script = ScriptedAgent(self.adapter, self.rink)
        (self.mode, self.pressure, self.stall, self.gap,
         self.retreat, self.preserve, self.cooldown) = genes

    def reset(self):
        self.base.reset()
        self.carrier = None
        self.position = None
        self.since = self.last_touch = self.transfer = -100
        self.score = (0, 0)
        self.attempt = None

    def legal(self, cell, occupied):
        return self.rink.inside(*cell) and cell not in occupied and not self.script.forbidden(cell)

    def preserve_action(self, action, carrier, receiver, enemies, occupied):
        intent = self.adapter.decode(action, True)
        if intent.kick is None:
            target = step_cell(carrier, intent.move)
            return (target[0] > carrier[0] and self.legal(target, occupied)
                    and min(manhattan(target, p) for p in enemies) >= 2)

        event, end, turns, _ = simulate(
            self.rink, *carrier, *intent.kick, self.script._kick_occ(carrier, occupied)
        )
        if event is not None:
            return event in (("goal", "right"), ("taken", "mate"))

        target = (end.cx, end.cy)
        ours = max(turns, min(manhattan(receiver, target), 1 + manhattan(carrier, target)))
        theirs = min(manhattan(enemy, target) for enemy in enemies)
        return target[0] - carrier[0] >= self.preserve and theirs >= ours + 1

    def arrival(self, carrier, receiver, target, enemies, kick, move, bank):
        ball = Ball.at_cell(*carrier)
        ball.kick(*kick)
        opponents = dict.fromkeys(enemies, "opponent")
        first = dict(opponents)
        if manhattan(carrier, receiver) >= self.script.min_pass:
            first[receiver] = "receiver"
        bounced = False
        for turn, blockers in enumerate((first, opponents | {target: "receiver"}), start=1):
            flight = step_ball(self.rink, ball, blockers)
            bounced |= bool(flight.bounces)
            if flight.event is not None:
                received = flight.event == ("taken", "receiver") and (move == STAY or turn == 2)
                return turn if received and (not bank or bounced) else None
            if (ball.cx, ball.cy) == target:
                return turn if not bank or bounced else None
            if not ball.moving:
                return None
        return None

    def pass_plan(self, carrier, receiver, enemies):
        moves = (STAY,) if self.mode == "direct" else MOVES
        if self.mode == "lead_only":
            moves = MOVES[1:]
        best = None
        for move in moves:
            target = step_cell(receiver, move)
            if not self.legal(target, (*enemies, carrier)):
                continue
            gain = target[0] - carrier[0]
            gap = min(manhattan(target, p) for p in enemies)
            if gain < -self.retreat or gap < self.gap or manhattan(carrier, target) < 2:
                continue
            dx, dy = target[0] - carrier[0], target[1] - carrier[1]
            angle = math.atan2(dy, dx)
            angles = [(angle + offset, False) for offset in (0, -0.09, 0.09)]
            if self.mode == "bank":
                walls = (-1 - target[1], 2 * self.rink.height - 1 - target[1])
                angles += [(math.atan2(y - carrier[1], dx), True) for y in walls]
            for aim, bank in angles:
                for speed in (1.5, 2.0, 2.5, 3.0):
                    action = self.adapter.encode_kick(aim, speed)
                    kick = self.adapter.decode(action, True).kick
                    turn = self.arrival(carrier, receiver, target, enemies, kick, move, bank)
                    if turn is None:
                        continue
                    rank = (3 * gain + 2 * gap - turn - int(move != STAY) - 2 * int(bank), -speed)
                    if best is None or rank > best[0]:
                        kind = "bank" if bank else "direct" if move == STAY else "lead"
                        best = (rank, action, move, kind)
        return None if best is None else best[1:]

    def act(self, obs):
        self.attempt = None
        fallback = self.base.act(obs)
        me, have, mate, mate_has, opps, occupied, _ = self.script._parse(obs)
        turn = int(obs["t"][0])
        score = tuple(obs["score"])
        if score != self.score or any(owns for _, owns in opps):
            self.score = score
            self.carrier = self.position = None
            self.transfer = -100
            return fallback
        if mate is None or not opps or not (have or mate_has):
            return fallback

        carrier, receiver = (me, mate) if have else (mate, me)
        owner = self.base.index if have else 1 - self.base.index
        if self.carrier is not None and owner != self.carrier and turn - self.last_touch <= 3:
            self.transfer = turn
        if (owner, carrier) != (self.carrier, self.position) or turn - self.last_touch > 1:
            self.since = turn
        self.carrier, self.position, self.last_touch = owner, carrier, turn
        enemies = tuple(sorted(cell for cell, _ in opps))
        if (obs["self"][3] > 0.5 or obs["mate"][3] > 0.5
                or turn - self.transfer < self.cooldown or turn - self.since < self.stall
                or min(manhattan(carrier, p) for p in enemies) > self.pressure):
            return fallback

        if self.mode == "wide":
            if have:
                return fallback
            cells = [(m, step_cell(receiver, m)) for m in (STAY, N, S)]
            valid = [(m, c) for m, c in cells if self.legal(c, (*enemies, carrier))]
            move, _ = max(valid, key=lambda pair: (
                min(4, min(manhattan(pair[1], p) for p in enemies))
                - abs(abs(pair[1][1] - carrier[1]) - 3), pair[0] == STAY
            ))
            return self.adapter.encode_move(move)

        if have and self.preserve_action(fallback, carrier, receiver, enemies, occupied):
            return fallback
        plan = self.pass_plan(carrier, receiver, enemies)
        if plan is None:
            return fallback
        kick, move, kind = plan
        if have:
            self.attempt = (turn, kind)
            return kick
        return self.adapter.encode_move(move)


def build_team(side, ids, env, genes):
    base = team3.make_team(side, ids, env)
    return {agent: EscapePlayer(base[agent], genes) for agent in ids}


def make_team(side, ids, env):
    path = Path(__file__).with_name("policy.json")
    genes = tuple(json.loads(path.read_text(encoding="utf-8"))["genes"])
    if len(genes) != len(SPACE) or any(gene not in options for gene, options in zip(genes, SPACE)):
        raise ValueError("Invalid Team 3 escape policy")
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

RIVALS = ("teams.team3", "two_field_box", "territory", "p05414", "two_field_fine")
FINAL = RIVALS + ("baselines.scripted", "baselines.learned", "teams.team2")
STARTS = (
    (((7, 1), (8, 3), (8, 1), (10, 3)), 0),
    (((8, 5), (11, 6), (9, 5), (12, 7)), 0),
    (((7, 6), (7, 9), (8, 6), (7, 5)), 0),
    (((8, 7), (2, 5), (3, 5), (7, 5)), 1),
    (((9, 2), (10, 4), (10, 2), (11, 3)), 0),
    (((13, 4), (15, 7), (14, 4), (17, 6)), 0),
)
METRICS = ("attempts", "direct", "lead", "bank", "completed", "eligible3",
           "kept3", "safe3", "eligible8", "shot8", "goal8")


def force_start(env, side, other, scene, seed):
    positions, owner = STARTS[scene]
    cells = list(positions)
    rng = random.Random(seed)
    for i in (2, 3):
        x, y = cells[i]
        cell = x + rng.choice((-1, 0, 1)), y + rng.choice((-1, 0, 1))
        if env.rink.inside(*cell) and cell not in cells and cell[0] >= env.crease:
            cells[i] = cell
    ids = env.members[side] + env.members[other]
    env.pos = {agent: (x if side == "red" else env.rink.width - 1 - x,
                      y if seed % 2 else env.rink.height - 1 - y)
               for agent, (x, y) in zip(ids, cells)}
    env.holder = ids[owner]
    env.ball = Ball.at_cell(*env.pos[env.holder])


def monitor(env, side, players, counts):
    pending = []
    step = env.step
    goal_side = "right" if side == "red" else "left"

    def checked_step(actions):
        turn, holder = env.t, env.holder
        player = players.get(holder)
        origin = env.pos.get(holder)
        result = step(actions)
        kick = next((event for event in env.events if event[0] == "kick"
                     and event[1] == holder), None)
        if player is not None and player.attempt is not None and player.attempt[0] == turn and kick:
            counts["attempts"] += 1
            counts[player.attempt[1]] += 1
            receiver = next(a for a in players if a != holder)
            pending.append({"start": turn, "receiver": receiver, "caught": False,
                            "lost": False, "shot": False, "goal": False})

        if pending:
            caught = {e[1] for e in env.events if e[0] in ("pickup", "intercept")}
            own_goal = any(e[:2] == ("goal", side) for e in env.events)
            goal_bound = own_goal or (player is not None and kick is not None and
                simulate(env.rink, *origin, *kick[2:], {}, max_steps=3)[0] == ("goal", goal_side))
            touches = caught | {e[1] for e in env.events if e[0] == "tackle"}
            opponent_touch = any(a not in players for a in touches) or (
                env.holder is not None and env.holder not in players and not own_goal)
            for trial in pending:
                age = env.t - trial["start"]
                if not trial["caught"] and age <= 2 and trial["receiver"] in caught:
                    trial["caught"] = True
                    counts["completed"] += 1
                trial["lost"] |= opponent_touch
                useful = age > 1 and trial["caught"] and not trial["lost"]
                trial["shot"] |= useful and goal_bound
                trial["goal"] |= useful and own_goal
                if age == 3:
                    counts["eligible3"] += 1
                    counts["kept3"] += env.holder in players or own_goal
                    counts["safe3"] += not trial["lost"]
                if age == 8:
                    counts["eligible8"] += 1
                    counts["shot8"] += trial["shot"]
                    counts["goal8"] += trial["goal"]
            pending[:] = [trial for trial in pending if env.t - trial["start"] < 8]
        return result

    env.step = checked_step


def game(job):
    genes, (rival, seed, swap, scene, steps) = job
    side, other = ("blue", "red") if swap else ("red", "blue")
    counts, players = Counter(), {}
    own = team3
    if genes is not None:
        own = ModuleType("team3_escape")
        own.TIER = TIER

        def make(color, ids, env):
            players.update(build_team(color, ids, env, genes))
            return players

        own.make_team = make

    original = match.make_env
    arena = None

    def game_env(*args, **kwargs):
        nonlocal arena
        arena = original(*args, **kwargs)
        if genes is not None:
            monitor(arena, side, players, counts)
        if scene is not None:
            reset = arena.reset

            def reset_scene(seed=None, options=None):
                _, info = reset(seed=seed, options=options)
                force_start(arena, side, other, scene, seed)
                return {a: arena.observe(a) for a in arena.agents}, info

            arena.reset = reset_scene
        return arena

    with patch.object(match, "make_env", game_env):
        result = match.play(own, opponent(rival), seed=seed, swap=swap,
                            env_kwargs={"max_steps": steps})
    gf, ga = result["score"][side], result["score"][other]
    possession = 0
    if scene is not None and arena.holder is not None:
        possession = 1 if arena.team[arena.holder] == side else -1
    forfeit = result["forfeit"][0] if result["forfeit"] else None
    return genes, rival, {
        "games": 1, "wins": int(gf > ga), "draws": int(gf == ga), "losses": int(gf < ga),
        "points": 3 * int(gf > ga) + int(gf == ga), "gf": gf, "ga": ga,
        "strikes": result["strikes"][side], "forfeits": int(forfeit == side),
        "rival_forfeits": int(forfeit == other), "possession": possession,
        **{k: counts[k] for k in METRICS},
    }


def deck(rivals, seed, count, steps):
    return [(rival, seed + i * 100 + rep, swap, None, steps)
            for i, rival in enumerate(rivals) for rep in range(count) for swap in (False, True)]


def evaluate(pool, policies, cases):
    keys = list(dict.fromkeys([None, *policies]))
    totals = {key: Counter() for key in keys}
    by_rival = {key: {} for key in keys}
    jobs = ((key, case) for case in cases for key in keys)
    for key, rival, row in pool.map(game, jobs, chunksize=2):
        totals[key].update(row)
        by_rival[key].setdefault(rival, Counter()).update(row)
    return totals, by_rival


def compare(row, control):
    return {**row, "delta_points": row["points"] - control["points"],
            "delta_gd": row["gf"] - row["ga"] - control["gf"] + control["ga"]}


def propose(rng, modes, archive, progress, count):
    keys = []
    for mode in modes:
        leaders = sorted((g for g in archive if g[0] == mode),
                         key=lambda g: train_rank(archive[g]), reverse=True)[:5]
        keys.extend(leaders[:1])
        for _ in range(count):
            genes = [mode, *(rng.choice(options) for options in SPACE[1:])]
            if leaders and rng.random() < 0.25 + 0.5 * progress:
                genes = list(rng.choice(leaders))
                for i in rng.sample(range(1, len(genes)), rng.choice((1, 2, 3))):
                    genes[i] = rng.choice(SPACE[i])
            keys.append(tuple(genes))
    return list(dict.fromkeys(keys))


def train_rank(row):
    n = row["games"] + 24
    return -row["forfeits"] / n, row["delta_points"] / n, row["delta_gd"] / n


def test_rank(row):
    return -row["forfeits"], row["delta_points"], row["delta_gd"], -row["strikes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=723061)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 61 or not math.isfinite(args.hours) or args.hours <= 0 or args.seed < 0:
        parser.error("Use a positive time budget, a nonnegative seed, and 1-61 workers.")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.json"
    config = {"hours": args.hours, "seed": args.seed, "smoke": args.smoke_test}
    state = {"config": config, "seconds": 0, "round": 0, "screenings": 0, "archive": []}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if config != state["config"]:
            parser.error("Resume using the same --hours, --seed and smoke setting.")
        if (out / "summary.json").exists():
            print(f"Already finished. See {out / 'summary.json'}")
            return
    elif any(out.iterdir()):
        parser.error("Use an empty output folder for a fresh run.")
    else:
        save(checkpoint, state)

    archive = {tuple(g): Counter(row) for g, row in state["archive"]}
    carried = state["seconds"]
    started = time.monotonic()

    def elapsed():
        return carried + time.monotonic() - started

    def checkpoint_now():
        state.update(seconds=elapsed(), archive=list(archive.items()))
        save(checkpoint, state)

    smoke = args.smoke_test
    steps = 100 if smoke else 600
    opponents = RIVALS[:2] if smoke else RIVALS
    finals = FINAL[:2] if smoke else FINAL
    print(f"Output folder: {out} | {args.workers} workers | round {state['round']}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while not state.get("search_done") and (
            state["round"] == 0 or (not smoke and elapsed() < 0.98 * args.hours * 3600)
        ):
            seed = args.seed + 1_001 * state["round"]
            rng = random.Random(seed)
            candidates = propose(rng, MODES, archive, elapsed() / (args.hours * 3600),
                                 1 if smoke else 5)
            scenes = [(opponents[(seed + i) % len(opponents)], seed + i, swap, i, 30)
                      for i in range(len(STARTS)) for swap in (False, True)]
            screen, _ = evaluate(pool, candidates, scenes)
            finalists = [
                max((g for g in candidates if g[0] == mode),
                    key=lambda g: (test_rank(compare(screen[g], screen[None])),
                                   screen[g]["possession"]))
                for mode in MODES
            ]
            if not smoke:
                finalists += rng.sample(candidates, 3)
                finalists += sorted(archive, key=lambda g: train_rank(archive[g]), reverse=True)[:3]
            full, _ = evaluate(pool, finalists, deck(opponents, seed, 1 if smoke else 2, steps))
            for genes, row in full.items():
                if genes is not None:
                    archive.setdefault(genes, Counter()).update(compare(row, full[None]))
            state["round"] += 1
            state["screenings"] += len(candidates)
            checkpoint_now()
            best = max(archive, key=lambda g: train_rank(archive[g]))
            print(f"Round {state['round']} | {elapsed() / 3600:.2f} h | "
                  f"{state['screenings']} screened | leader {best[0]}", flush=True)

        state["search_done"] = True
        checkpoint_now()
        qualification = out / "qualification.json"
        if qualification.exists():
            qualified = json.loads(qualification.read_text(encoding="utf-8"))
        else:
            leaders = sorted(archive, key=lambda g: train_rank(archive[g]), reverse=True)
            shortlist = list(dict.fromkeys(leaders[:3] + [
                g for mode in MODES for g in [k for k in leaders if k[0] == mode][:2]
            ]))
            print(f"Qualifying {len(shortlist)} candidates", flush=True)
            rows, _ = evaluate(pool, shortlist, deck(finals, args.seed + 800_000_000,
                                                    1 if smoke else 6, steps))
            qualified = [{"genes": g, **compare(rows[g], rows[None])} for g in shortlist]
            qualified.sort(key=test_rank, reverse=True)
            save(qualification, qualified)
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
                cases = deck(finals, args.seed + 900_000_000 + 10_000 * block,
                             1 if smoke else 24, steps)
                print(f"Holdout {block + 1}: {len(cases)} paired cases", flush=True)
                rows, by = evaluate(pool, [genes], cases)
                report = {"team3": rows[None], "challenger": compare(rows[genes], rows[None]),
                          "opponents": {r: compare(by[genes][r], by[None][r]) for r in finals}}
                save(path, report)
                checkpoint_now()
            blocks.append(report)
            print(f"Block {block + 1}: {report['challenger']['delta_points']:+d} points", flush=True)

    gains = [report["challenger"]["delta_points"] for report in blocks]
    clean = all(report["challenger"]["forfeits"] == 0
                and report["challenger"]["strikes"] <= report["team3"]["strikes"]
                and report["challenger"]["rival_forfeits"] <= report["team3"]["rival_forfeits"]
                for report in blocks)
    promote = not smoke and clean and min(gains) >= 0 and sum(gains) > 0
    if promote:
        package = out / "team3_escape"
        package.mkdir(exist_ok=True)
        source = Path(__file__).read_text(encoding="utf-8-sig")
        (package / "__init__.py").write_text(source.split("\n# TRAINING ONLY\n", 1)[0] + "\n",
                                              encoding="utf-8")
        save(package / "policy.json", policy)
    save(out / "summary.json", {"config": config, "hours": elapsed() / 3600,
         "rounds": state["round"], "screenings": state["screenings"],
         "finalist": policy, "blocks": blocks, "recommended": promote})
    print("Smoke test complete." if smoke else "Recommend challenger." if promote else "Keep Team 3.",
          flush=True)


if __name__ == "__main__":
    main()