"""Render initial, pre-transition, swapped, and final policies from a training run."""
import argparse
from pathlib import Path

import gymnasium as gym
from PIL import Image, ImageDraw, ImageFont
import torch

from reinforce_lunar import NORMAL, SWAPPED, ROOT, make_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "runs" / "transition_500_seed0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    segments = [
        ("Untrained agent", "ckpt_init.pt", NORMAL),
        ("Trained (before transition)", "ckpt_switch.pt", NORMAL),
        ("Same agent, fully reversed controls", "ckpt_switch.pt", SWAPPED),
        ("Final agent (fully reversed controls)", "reinforce_lunar.pt", SWAPPED),
    ]
    for _, name, _ in segments:
        if not (args.run_dir / name).is_file():
            parser.error(f"missing {args.run_dir / name}; complete training first")
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    policy = make_policy(env.observation_space.shape[0], env.action_space.n)
    font = ImageFont.load_default(size=20)
    frames = []

    def label(title, total):
        img = Image.fromarray(env.render())
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), title, fill="white", font=font)
        draw.text((10, 36), f"return: {total:7.1f}", fill="white", font=font)
        return img

    try:
        for title, name, mapping in segments:
            policy.load_state_dict(torch.load(args.run_dir / name, weights_only=True))
            policy.eval()
            torch.manual_seed(args.seed)
            obs, _ = env.reset(seed=args.seed)
            total, step, done = 0.0, 0, False
            while not done:
                if step % 2 == 0:
                    frames.append(label(title, total))
                with torch.no_grad():
                    logits = policy(torch.as_tensor(obs, dtype=torch.float32))
                    action = torch.distributions.Categorical(logits=logits).sample().item()
                obs, reward, terminated, truncated, _ = env.step(mapping[action])
                total += reward
                step += 1
                done = terminated or truncated
            frames.extend([label(title, total)] * 15)
            print(f"{title}: return {total:.1f} ({step} steps)", flush=True)
        output = args.run_dir / "lunar.gif"
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=40, loop=0)
        print(f"Saved {output.resolve()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
