"""Train a model on this folder's task suite: 4 engines (left/right angled boosters + left/right side engines).

    python run.py                                  # every task, mlp
    python run.py --suite booster                  # one task
    python run.py --suite booster 2landing --model mlp --episodes 1000
    python run.py --suite 2landing --pad-switch hazard --pad-hazard 0.002 --pad-ramp 300 --pad-mode mix

Tasks
    booster    lunar_booster.py: the left angled booster is weakened for part of training (BOOSTER_* below)
    2landing   lunar_2landing.py: two pads, +100 and -100; which pad is good can switch, at a rate and
               speed you choose (PAD_* below, or the --pad-* flags; details in pad_shift.py)
    tethered   lunar_tethered.py: two landers joined by a rope, one Agent each (see run_tethered.py);
               default run_tethered.EPISODES episodes; no episodes.json (the viewer is single-lander), final.gif instead

Outputs go to outputs/<task>_<model>/: checkpoints, returns.png, and episodes.json for ../view_episodes.py.
"""
import argparse
import importlib
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # shared episode_recorder.py
from episode_recorder import EpisodeRecorder  # noqa: E402

import lunar_2landing  # noqa: E402
from pad_shift import SWITCH_MODES, PadShift  # noqa: E402
import lunar_booster  # noqa: E402
import run_tethered  # noqa: E402

SUITE_NAME = "4 boosters"
EPISODES = 9000
RECORD_EVERY = 100  # every RECORD_EVERY-th episode is saved for the viewer

# ---- booster task: weakened engine ----
BOOSTER_ENGINE = "left_main_scale"    # env attribute scaling the left angled booster's power
BOOSTER_SCALE = 0.0                   # power while weakened
BOOSTER_WEAK = (1 / 3, 2 / 3)         # weakened between these fractions of training

# ---- 2landing task: which pad is good, how often that changes, and how fast ----
PAD_START = "left"          # good pad at the start of training
PAD_SWITCH = "at"           # "never", "at" (swap at each PAD_SWITCH_AT fraction of training),
                            # "every" (swap every PAD_SWITCH_EVERY episodes),
                            # "hazard" (swap with probability PAD_HAZARD each episode), "random" (coin flip per episode)
PAD_SWITCH_AT = (1 / 3, 2 / 3)
PAD_SWITCH_EVERY = 1500
PAD_HAZARD = 0.001          # for "hazard": expected 1 / PAD_HAZARD episodes between swaps
PAD_RAMP = 0                # episodes each swap takes; 0 = instant (the original behaviour)
PAD_MODE = "blend"          # during a ramp: "blend" slides the pad reward, "mix" shifts the odds of which pad pays
PAD_SEED = 0                # for "hazard", "random", and "mix"


def booster_schedule(episodes):
    lo, hi = (int(f * episodes) for f in BOOSTER_WEAK)

    def schedule(env, episode):
        scale = BOOSTER_SCALE if lo <= episode < hi else 1.0
        if getattr(env, BOOSTER_ENGINE) != scale:
            setattr(env, BOOSTER_ENGINE, scale)
            return f"{BOOSTER_ENGINE} -> {scale}"
        return None
    return schedule


def pad_schedule(episodes):
    shift = PadShift(episodes, start=PAD_START, switch=PAD_SWITCH, at=PAD_SWITCH_AT, every=PAD_SWITCH_EVERY,
                     hazard=PAD_HAZARD, ramp=PAD_RAMP, seed=PAD_SEED)
    seeded = []

    def schedule(env, episode):
        if not seeded:  # once per run: the mode, and the generator "mix" draws each episode's pad from
            env.pad_mode = PAD_MODE
            env.pad_rng = np.random.default_rng(PAD_SEED)
            seeded.append(True)
        env.pad_scale, msg = shift(episode)
        return None if PAD_SWITCH == "random" else msg
    return schedule


TASKS = {
    "booster": (lunar_booster.LunarLander, booster_schedule),
    "2landing": (lunar_2landing.LunarLander, pad_schedule),
    "tethered": (None, None),  # trained by run_tethered.train
}
MODELS = sorted(p.stem for p in (HERE / "models").glob("*.py") if p.stem != "__init__")


def plot_returns(returns, changes, path, title):
    r = np.asarray(returns)
    mean = np.convolve(r, np.ones(20) / 20, mode="valid") if len(r) >= 20 else r
    plt.figure(figsize=(9, 4))
    plt.plot(r, color="#3987e5", alpha=0.25, linewidth=1)
    plt.plot(np.arange(len(mean)) + len(r) - len(mean), mean, color="#3987e5", linewidth=2, label="20-episode mean")
    for e in changes[:50]:
        plt.axvline(e, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("episode"); plt.ylabel("return"); plt.title(title); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path); plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", nargs="+", default=["all"], choices=["all", *TASKS], help="tasks to run (default: all)")
    ap.add_argument("--model", default="mlp", choices=MODELS)
    ap.add_argument("--episodes", type=int, default=None,
                    help=f"default: {EPISODES}; tethered: {run_tethered.EPISODES}")
    pad = ap.add_argument_group("2landing: how often and how fast the good pad changes (defaults: PAD_* constants)")
    pad.add_argument("--pad-switch", choices=SWITCH_MODES, help=f"when the good pad changes (default {PAD_SWITCH})")
    pad.add_argument("--pad-every", type=int, help=f"episodes between swaps for --pad-switch every (default {PAD_SWITCH_EVERY})")
    pad.add_argument("--pad-hazard", type=float, help=f"swap probability per episode for --pad-switch hazard (default {PAD_HAZARD})")
    pad.add_argument("--pad-ramp", type=int, help=f"episodes each swap takes, 0 = instant (default {PAD_RAMP})")
    pad.add_argument("--pad-mode", choices=lunar_2landing.PAD_MODES, help=f"what a swap in progress means (default {PAD_MODE})")
    pad.add_argument("--pad-seed", type=int, help=f"seed for hazard, random and mix (default {PAD_SEED})")
    args = ap.parse_args()
    overrides = {"PAD_SWITCH": args.pad_switch, "PAD_SWITCH_EVERY": args.pad_every, "PAD_HAZARD": args.pad_hazard,
                 "PAD_RAMP": args.pad_ramp, "PAD_MODE": args.pad_mode, "PAD_SEED": args.pad_seed}
    globals().update({k: v for k, v in overrides.items() if v is not None})

    tasks = list(TASKS) if "all" in args.suite else list(dict.fromkeys(args.suite))
    model = importlib.import_module(f"models.{args.model}")
    for task in tasks:
        make_env, make_schedule = TASKS[task]
        episodes = args.episodes or (run_tethered.EPISODES if task == "tethered" else EPISODES)
        title = f"{SUITE_NAME} · {task} · {args.model}"
        print(f"=== {title} ({episodes} episodes)")
        out = HERE / "outputs" / f"{task}_{args.model}"
        if task == "tethered":
            if not hasattr(model, "Agent"):
                raise SystemExit(f"models/{args.model}.py has no Agent class; tethered needs one per lander")
            run_tethered.train(model, episodes, out, title)
            print(f"saved {out.relative_to(HERE.parent)}/")
            continue
        # gym.make adds a 1000-step TimeLimit; constructing the class directly does not
        env = gym.wrappers.TimeLimit(make_env(continuous=True), max_episode_steps=1000)
        recorder = EpisodeRecorder(out / "episodes.json", env, run=title,
                                   every=RECORD_EVERY, last_episode=episodes - 1)
        changes, inner = [], make_schedule(episodes)

        def schedule(env_u, episode, inner=inner, changes=changes):
            msg = inner(env_u, episode)
            if msg:
                changes.append(episode)
            return msg

        returns = model.train(env, episodes, schedule, recorder, out)
        plot_returns(returns, changes, out / "returns.png", title)
        env.close()
        print(f"saved {out.relative_to(HERE.parent)}/")


if __name__ == "__main__":
    main()
