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
from teams import team3_1 as foundation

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


# TRAINING ONLY
import argparse
import csv
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import monotonic
from types import ModuleType

from grid2v2.match import make_env, play
from overnight_joint import rival
from overnight_teamplay import save

ROOT = Path(__file__).resolve().parents[1]
TRAIN = (
    "teams.team3_1", "teams.team3", "escape", "territory",
    "p05414", "baselines.learned",
)
EVALUATE = (*TRAIN, "baselines.scripted", "baselines.scripted_box")
GAMMA = 0.99
GAE = 0.95


def opponent_name(swap):
    return ("blue", "red") if swap else ("red", "blue")


def sample(logits, masks, epsilon, rng):
    scores = np.where(masks, logits, -np.inf).astype(np.float64)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p = (1 - epsilon) * p + epsilon * masks / masks.sum(axis=1, keepdims=True)

    picks = np.array([rng.choice(OPTIONS, p=row) for row in p], dtype=np.int64)
    logp = np.log(p[np.arange(2), picks]).astype(np.float32)
    entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1).mean())
    return picks, logp, entropy


def collect(job):
    weights, name, seed, swap, steps, epsilon = job
    rng = np.random.default_rng(seed)
    side, other = opponent_name(swap)
    teams = {side: foundation, other: rival(name)}
    env = make_env(teams["red"], teams["blue"], max_steps=steps)
    obs, _ = env.reset(seed=seed)
    ids = env.members[side]

    ours = build_team(side, ids, env, weights)
    theirs = teams[other].make_team(other, env.members[other], env)
    for player in (*ours.values(), *theirs.values()):
        player.reset()

    history = []
    while env.agents:
        fallback = {a: player.base.act(obs[a]) for a, player in ours.items()}
        states, actions, masks = (
            np.stack(x) for x in zip(*(ours[a].inputs(obs[a], fallback[a]) for a in ids))
        )

        # The critic receives both views and the identity of the last kicker.
        last_kick = np.array(
            [env.ball.moving and env.last_kicker == a for a in ids + env.members[other]],
            dtype=np.float32,
        )
        critic = np.concatenate((states.reshape(-1), last_kick))
        picks, logp, entropy = sample(
            actor_scores(states, actions, weights), masks, epsilon, rng
        )
        our_actions = {
            a: actions[i, choice, 1:].copy()
            for i, (a, choice) in enumerate(zip(ids, picks))
        }

        reward = 0.0
        for _ in range(INTERVAL):
            their_actions = {a: player.act(obs[a]) for a, player in theirs.items()}
            obs, rewards, _, _, _ = env.step({**our_actions, **their_actions})
            reward += rewards[ids[0]]
            if not env.agents:
                reward += (env.score[side] > env.score[other]) - (
                    env.score[side] < env.score[other]
                )
                break
            if env.t % INTERVAL:
                our_actions = {a: player.base.act(obs[a]) for a, player in ours.items()}

        history.append((states, actions, masks, critic, picks, logp, reward, entropy))

    return tuple(np.stack(column) for column in zip(*history)), env.t


def make_model(torch):
    nn = torch.nn
    actor = nn.Sequential(nn.Linear(OBS_SIZE + 5, 64), nn.Tanh(), nn.Linear(64, 1))
    critic = nn.Sequential(nn.Linear(2 * OBS_SIZE + 4, 64), nn.Tanh(), nn.Linear(64, 1))
    nn.init.zeros_(actor[-1].weight)
    nn.init.zeros_(actor[-1].bias)
    return nn.ModuleDict({"actor": actor, "critic": critic})


def actor_weights(model):
    return tuple(p.detach().cpu().numpy().copy() for p in model["actor"].parameters())


def update(torch, model, optimizer, episodes, epsilon, entropy_weight):
    states, actions, masks, critic, picks, old_logp, rewards, ent = (
        np.stack(column) for column in zip(*episodes)
    )

    targets = torch.as_tensor(critic)
    with torch.no_grad():
        values = model["critic"](targets).squeeze(-1).numpy()

    advantages = np.zeros_like(values)
    carry = np.zeros(len(episodes), dtype=np.float32)
    next_value = 0.0
    for t in range(values.shape[1] - 1, -1, -1):
        delta = rewards[:, t] + GAMMA * next_value - values[:, t]
        carry = delta + GAMMA * GAE * carry
        advantages[:, t] = carry
        next_value = values[:, t]

    returns = torch.as_tensor((advantages + values).reshape(-1))
    adv = torch.as_tensor(advantages.reshape(-1))
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    count = len(adv)

    states = torch.as_tensor(states.reshape(count, 2, OBS_SIZE))
    actions = torch.as_tensor(actions.reshape(count, 2, OPTIONS, 5))
    masks = torch.as_tensor(masks.reshape(count, 2, OPTIONS))
    picked = torch.as_tensor(picks.reshape(count, 2, 1))
    old = torch.as_tensor(old_logp.reshape(count, 2))
    targets = targets.reshape(count, -1)

    for _ in range(4):
        for batch in torch.randperm(count).split(256):
            options = actions[batch]
            obs = states[batch, :, None, :].expand(-1, -1, OPTIONS, -1)
            logits = model["actor"](torch.cat((obs, options), dim=-1)).squeeze(-1)
            logits = logits + FALLBACK_BIAS * options[..., 0]
            legal = masks[batch]
            logits = logits.masked_fill(~legal, -torch.inf)
            policy = logits.softmax(-1)

            # PPO uses the same exploration mixture that collected the actions.
            mix = (1 - epsilon) * policy + epsilon * legal / legal.sum(-1, keepdim=True)
            logp = mix.gather(-1, picked[batch]).squeeze(-1).clamp_min(1e-12).log()
            ratio = (logp - old[batch]).exp()

            team_adv = adv[batch, None]
            objective = torch.minimum(
                ratio * team_adv,
                ratio.clamp(0.8, 1.2) * team_adv,
            )
            entropy = -(policy * policy.clamp_min(1e-12).log()).sum(-1).mean()
            v = model["critic"](targets[batch]).squeeze(-1)
            value_loss = (v - returns[batch]).square().mean()
            loss = -objective.mean() + 0.5 * value_loss - entropy_weight * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    return float((picks != 0).mean()), float(ent.mean())


def match_job(job):
    weights, name, seed, swap, steps = job
    players = {}
    team = foundation

    if weights is not None:
        team = ModuleType("mappo")

        def make(side, ids, env):
            players.update(build_team(side, ids, env, weights))
            return players

        team.TIER, team.make_team = TIER, make

    side, other = opponent_name(swap)
    result = play(
        team, rival(name), seed=seed, swap=swap, budget=0.025,
        env_kwargs={"max_steps": steps},
    )
    gf, ga = result["score"][side], result["score"][other]
    return {
        "rival": name, "seed": seed, "swap": swap, "gf": gf, "ga": ga,
        "strikes": result["strikes"][side],
        "rival_strikes": result["strikes"][other],
        "forfeit": result["forfeit"],
        "max_ms": result["slowest_act_ms"][side],
        "choices": sum(p.choices for p in players.values()),
        "overrides": sum(p.overrides for p in players.values()),
    }


def evaluate(pool, weights, names, seed, count, steps):
    cases = product(names, range(seed, seed + count), (False, True))
    jobs = ((weights, name, s, swap, steps) for name, s, swap in cases)
    return list(pool.map(match_job, jobs, chunksize=2))


def summarize(rows):
    wins = sum(r["gf"] > r["ga"] for r in rows)
    draws = sum(r["gf"] == r["ga"] for r in rows)
    points = 3 * wins + draws
    return dict(
        wins=wins, draws=draws, losses=len(rows) - wins - draws, points=points,
        ppg=points / len(rows),
        goal_diff=sum(r["gf"] - r["ga"] for r in rows),
        strikes=sum(r["strikes"] for r in rows),
        forfeits=sum(bool(r["forfeit"]) for r in rows),
        rival_strikes=sum(r["rival_strikes"] for r in rows),
        max_ms=max(r["max_ms"] for r in rows),
        eval_override=sum(r["overrides"] for r in rows) / max(1, sum(r["choices"] for r in rows)),
    )


def graph(out, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temp = out / "curve.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temp.replace(out / "curve.csv")

    x = [r["turns"] for r in history]
    fig, (score, exploration) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5))
    score.axhline(history[0]["ppg"], color="gray", linestyle="--", label="Team 3.1")
    score.plot(x, [r["ppg"] for r in history], "o-", label="MAPPO")
    score.set_ylabel("Validation points per game")
    score.legend()

    exploration.plot(
        x[1:], [100 * r["train_override"] for r in history[1:]],
        "o-", label="Training overrides",
    )
    exploration.plot(
        x[1:], [100 * r["epsilon"] for r in history[1:]],
        "--", label="Uniform exploration",
    )
    exploration.set(
        xlabel="Training simulator turns", ylabel="Action choices (%)", ylim=(0, 100)
    )
    exploration.legend()
    for ax in (score, exploration):
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out / "curve.pdf")
    plt.close(fig)


def persist(torch, path, model, optimizer, state):
    temp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "state": state,
    }, temp)
    temp.replace(path)


def export(out, weights):
    package = out / "candidate"
    package.mkdir(exist_ok=True)
    runtime = Path(__file__).read_text(encoding="utf-8-sig").split("# TRAINING ONLY", 1)[0]
    local = runtime.replace(
        "from teams import team3_1 as foundation",
        "from . import team3_1 as foundation",
    )
    (package / "__init__.py").write_text(local, encoding="utf-8")
    save(package / "policy.json", {"actor": [a.tolist() for a in weights]})
    shutil.copytree(
        Path(foundation.__file__).parent,
        package / "team3_1",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--checkpoint-minutes", type=float, default=30)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--eval-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if min(args.hours, args.checkpoint_minutes, args.workers, args.eval_workers) <= 0:
        p.error("Hours, interval, and worker counts must be positive.")

    import torch

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    smoke = args.smoke_test
    steps = 60 if smoke else 600
    have_escape = (ROOT / "data/team3_escape_8h/finalist_policy.json").is_file()
    train_names = tuple(n for n in TRAIN if have_escape or n != "escape")
    eval_names = tuple(n for n in EVALUATE if have_escape or n != "escape")
    if smoke:
        train_names = eval_names = ("baselines.scripted", "baselines.learned")

    config = dict(
        hours=args.hours, smoke=smoke, seed=args.seed,
        train=list(train_names), evaluation=list(eval_names),
    )
    conf = out / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != config:
        p.error("Use the same hours, seed, and opponent configuration to resume.")
    save(conf, config)

    if (out / "report.json").exists():
        print("Run already complete. See report.json.")
        return

    model = make_model(torch)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    resume = out / "resume.pt"
    history_file = out / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    state = dict(
        updates=0, turns=0, seconds=0.0, epsilon=0.0,
        train_override=0.0, entropy=0.0,
    )

    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        state = saved["state"]

    budget = args.hours * 3600
    checkpoint_seconds = args.checkpoint_minutes * 60
    print(f"Output: {out.resolve()} | Resuming at update {state['updates']}, {state['turns']} turns")

    with ProcessPoolExecutor(max_workers=args.workers) as train_pool, \
         ProcessPoolExecutor(max_workers=args.eval_workers) as eval_pool:
        last_print = monotonic()

        while True:
            weights = actor_weights(model)
            n = state["updates"]
            complete = n >= 2 if smoke else state["seconds"] >= budget
            last = history[-1] if history else None
            due = complete or smoke or n == 1 or last is None

            if last is not None:
                due |= state["seconds"] // checkpoint_seconds > last["seconds"] // checkpoint_seconds

            if due and (last is None or n != last["updates"]):
                print(f"Evaluating checkpoint {n} at {state['turns']} training turns.")
                persist(torch, checkpoints / f"update_{n:06}.pt", model, optimizer, state)
                score = evaluate(
                    eval_pool, weights, eval_names,
                    args.seed + 21000, 1 if smoke else 2, steps,
                )
                metrics = summarize(score)
                save(checkpoints / f"update_{n:06}_matches.json", score)
                history.append({**state, **metrics})
                save(history_file, history)
                graph(out, history)
                print(
                    f"Checkpoint {n}: {metrics['wins']}-{metrics['draws']}-{metrics['losses']} "
                    f"W-D-L, {metrics['ppg']:.3f} points/game, {metrics['strikes']} strikes."
                )

            if complete:
                break

            fraction = (n / 2) if smoke else state["seconds"] / budget
            decay = min(1.0, fraction / 0.70)
            epsilon = 0.30 - 0.25 * decay
            entropy_weight = 0.04 - 0.035 * decay

            start = monotonic()
            rng = random.Random(args.seed + n)
            names = rng.choices(train_names, k=args.workers)
            jobs = [
                (
                    weights, name, args.seed + 100000 + n * 1009 + i,
                    bool((n + i) % 2), steps, epsilon,
                )
                for i, name in enumerate(names)
            ]
            episodes, turns = zip(*train_pool.map(collect, jobs))
            override, ent = update(torch, model, optimizer, episodes, epsilon, entropy_weight)
            state = dict(
                updates=n + 1,
                turns=state["turns"] + sum(turns),
                seconds=state["seconds"] + monotonic() - start,
                epsilon=epsilon,
                train_override=override,
                entropy=ent,
            )
            persist(torch, resume, model, optimizer, state)

            if n == 0 or monotonic() - last_print >= 30:
                print(
                    f"Update {n + 1} | {state['turns']} turns | {state['seconds'] / 60:.1f} min | "
                    f"{epsilon:.0%} exploration mix | {override:.0%} training overrides."
                )
                last_print = monotonic()

        best = max(
            history,
            key=lambda r: (
                -r["forfeits"], -r["strikes"], r["points"], r["goal_diff"], -r["updates"]
            ),
        )
        checkpoint = checkpoints / f"update_{best['updates']:06}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        weights = actor_weights(model)

        blocks = []
        for offset in (31000, 41000):
            print(f"Holdout block at seed {args.seed + offset}.")
            arms = {
                label: evaluate(
                    eval_pool, arm, eval_names,
                    args.seed + offset, 1 if smoke else 6, steps,
                )
                for label, arm in (("team3_1", None), ("mappo", weights))
            }
            save(out / f"holdout_{offset}.json", arms)
            blocks.append({label: summarize(rows) for label, rows in arms.items()})

    scripted_ok = True
    if not smoke:
        for offset in (31000, 41000):
            arms = json.loads((out / f"holdout_{offset}.json").read_text())
            points = {
                label: summarize([r for r in rows if r["rival"] == "baselines.scripted"])["points"]
                for label, rows in arms.items()
            }
            scripted_ok &= points["mappo"] >= points["team3_1"]

    promote = not smoke and scripted_ok and all(
        b["mappo"]["points"] > b["team3_1"]["points"]
        and b["mappo"]["strikes"] == 0
        and b["mappo"]["forfeits"] == 0
        for b in blocks
    )
    export(out, weights)
    report = dict(
        best_update=best["updates"],
        last_update=state["updates"],
        recommendation="Promote MAPPO" if promote else "Keep Team 3.1",
        holdouts=blocks,
    )
    save(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()