"""REINFORCE on LunarLander with an instant or gradual control reversal."""
import argparse
import csv
import json
from pathlib import Path
import random

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

GAMMA = 0.99
LR_default = 1e-3
LR_peak = 1e-3
EPISODES = 6000
SWITCH = 1500
TRANSITION_EPISODES = 500  # 0 = instant swap; larger = slower transition
BATCH_EPISODES = 10
ANNEAL_EPISODES = 30
# Keep results at the repository root after the scripts were moved to legacy.
ROOT = Path(__file__).resolve().parents[2]
NORMAL = [0, 1, 2, 3]
SWAPPED = [0, 3, 2, 1]


def swap_probability(episode, switch, transition_episodes):
    """Episode indices are zero-based; duration 0 reproduces the abrupt swap."""
    if transition_episodes < 0:
        raise ValueError("transition_episodes must be nonnegative")
    if episode < switch:
        return 0.0
    if transition_episodes == 0:
        return 1.0
    return min(1.0, (episode - switch) / transition_episodes)


class RemapActions(gym.ActionWrapper):
    def __init__(self, env, seed=0):
        super().__init__(env)
        self.swap_probability = 0.0
        # This RNG is independent of policy sampling and environment randomness.
        self.rng = random.Random(seed)

    def action(self, a):
        if self.swap_probability == 0.0:
            return NORMAL[a]
        if self.swap_probability == 1.0:
            return SWAPPED[a]
        mapping = SWAPPED if self.rng.random() < self.swap_probability else NORMAL
        return mapping[a]


def make_policy(obs_dim, n_actions):
    return nn.Sequential(
        nn.Linear(obs_dim, 128), nn.Tanh(),
        nn.Linear(128, 128), nn.Tanh(),
        nn.Linear(128, n_actions),
    )


def lr_scheduler(ep, switch=SWITCH):
    if ep < switch or ep >= switch + ANNEAL_EPISODES:
        return LR_default
    return LR_peak - (LR_peak - LR_default) * ((ep - switch) / ANNEAL_EPISODES)


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    log_probs, rewards = [], []
    done = False
    while not done:
        logits = policy(torch.as_tensor(obs, dtype=torch.float32))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        obs, reward, terminated, truncated, _ = env.step(action.item())
        log_probs.append(dist.log_prob(action))
        rewards.append(reward)
        done = terminated or truncated
    return torch.stack(log_probs), rewards


def discounted_returns(rewards):
    total, out = 0.0, []
    for reward in reversed(rewards):
        total = reward + GAMMA * total
        out.append(total)
    return torch.tensor(out[::-1], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--switch", type=int, default=SWITCH,
                        help="number of completed episodes before transition starts")
    parser.add_argument("--transition-episodes", type=int, default=TRANSITION_EPISODES,
                        help="0 = instant reversal; positive = gradual probabilistic reversal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path,
                        help="new directory for checkpoints, plot, returns, and configuration")
    args = parser.parse_args()
    if args.episodes <= 0 or not 0 <= args.switch < args.episodes:
        parser.error("require episodes > 0 and 0 <= switch < episodes")
    if args.transition_episodes < 0:
        parser.error("transition-episodes must be nonnegative")
    if args.switch + args.transition_episodes >= args.episodes:
        parser.error("include at least one episode with fully reversed controls")

    out = args.output_dir or ROOT / "runs" / f"transition_{args.transition_episodes}_seed{args.seed}"
    if out.exists():
        parser.error(f"output directory already exists: {out}; choose a new --output-dir")
    out.mkdir(parents=True)
    config = vars(args).copy()
    config["output_dir"] = str(out.resolve())
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = RemapActions(gym.make("LunarLander-v3"), seed=args.seed)
    policy = make_policy(env.observation_space.shape[0], env.action_space.n)
    opt = torch.optim.Adam(policy.parameters(), lr=LR_default)
    torch.save(policy.state_dict(), out / "ckpt_init.pt")
    returns, probabilities = [], []

    try:
        for batch_start in range(0, args.episodes, BATCH_EPISODES):
            batch_size = min(BATCH_EPISODES, args.episodes - batch_start)
            all_logp, all_ret = [], []
            for episode in range(batch_start, batch_start + batch_size):
                if episode == args.switch:
                    torch.save(policy.state_dict(), out / "ckpt_switch.pt")
                    print("Starting control transition", flush=True)
                env.swap_probability = swap_probability(
                    episode, args.switch, args.transition_episodes)
                logp, rewards = run_episode(env, policy, seed=args.seed + episode)
                all_logp.append(logp)
                all_ret.append(discounted_returns(rewards))
                returns.append(sum(rewards))
                probabilities.append(env.swap_probability)
            for group in opt.param_groups:
                group["lr"] = lr_scheduler(batch_start, args.switch)
            logp, ret = torch.cat(all_logp), torch.cat(all_ret)
            adv = (ret - ret.mean()) / (ret.std(unbiased=False) + 1e-8)
            loss = -(logp * adv).sum() / batch_size
            opt.zero_grad()
            loss.backward()
            opt.step()
            print(f"episode {len(returns):5d}  avg return (last 100): "
                  f"{np.mean(returns[-100:]):8.1f}  swap probability: "
                  f"{env.swap_probability:.1%}", flush=True)
    finally:
        env.close()

    torch.save(policy.state_dict(), out / "reinforce_lunar.pt")
    with (out / "returns.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode_index", "return", "swap_probability"])
        writer.writerows(zip(range(len(returns)), returns, probabilities))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    a1.plot(returns, alpha=0.3, label="Episode return")
    window = min(20, len(returns))
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    a1.plot(np.arange(window - 1, len(returns)), smooth, label=f"{window}-episode average")
    a1.set_ylabel("Return")
    a1.legend()
    a2.plot(probabilities)
    a2.set_ylabel("Swap probability")
    a2.set_xlabel("Episode index (zero-based)")
    for ax in (a1, a2):
        ax.axvline(args.switch, color="black", linestyle="--")
        if args.transition_episodes:
            ax.axvspan(args.switch, args.switch + args.transition_episodes,
                       color="orange", alpha=0.15)
    fig.suptitle(f"Transition: {args.transition_episodes} episodes; seed: {args.seed}")
    fig.tight_layout()
    fig.savefig(out / "figure.png")
    plt.close(fig)
    print(f"Saved results to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
