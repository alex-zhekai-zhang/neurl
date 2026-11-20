# neurl

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install setuptools wheel swig
python -m pip install --no-build-isolation "gymnasium[box2d]" torch matplotlib pillow
```

## Usage

The original REINFORCE scripts now live in `legacy/old_scripts/`. Run the
commands below from the repository root. The configurable control-reversal
experiment still saves its results in the root `runs/` directory.

```bash
# REINFORCE on CartPole; left/right swap at SWITCH
python legacy/old_scripts/reinforce_cartpole.py

# LunarLander: instant reversal versus gradual probabilistic reversal
python legacy/old_scripts/reinforce_lunar.py --transition-episodes 0 --seed 0
python legacy/old_scripts/reinforce_lunar.py --transition-episodes 500 --seed 0

# render an animation from either completed run
python legacy/old_scripts/animate_lunar.py --run-dir runs/transition_500_seed0

# reinforce_lunar.py + at the switch, reset policy entropy to the untrained level
python legacy/old_scripts/reinforce_lunar_reset.py [--seed 0]              # with reset
python legacy/old_scripts/reinforce_lunar_reset.py [--seed 0] --no-reset   # same code, no reset

# phase 1: train trunk from scratch, 4x4 action-connect layer frozen at identity
# switch:  swap left/right engines, check the permutation matrix restores the policy exactly
# phase 2: train only the action-connect layer (--phase2 connect) or the whole network (--phase2 all)
python legacy/old_scripts/remap_lunar.py [--phase2 connect|all] [--reset-entropy] [--switch 3000] [--post-episodes 5000] \
                      [--lr 1e-3] [--connect-lr 1e-2] [--trunk-lr 1e-3] [--seed 0] [--eval-episodes 20]

# entropy, gradient norm, and return under random weight perturbations, on swapped controls
python legacy/old_scripts/probe_plateau.py <ckpt in checkpoints/remap_lunar/> [...] [--directions 8] [--episodes 10]
```

### Configurable LunarLander transition

`reinforce_lunar.py` accepts `--episodes` (6000), `--switch` (1500),
`--transition-episodes` (500), `--seed` (0), and `--output-dir`.
Episode indices start at zero. Before `--switch`, controls are normal.
For duration D > 0, the probability of swapped controls at episode e is
`min(1, (e - switch) / D)`. For D = 0, controls reverse instantly at the switch.
During transition, a new normal/swapped mapping is drawn for each action;
this introduces temporary control uncertainty, not reduced engine strength.
The reward formula is unchanged. Learning rate and transition rate are separate.

Runs are saved under `runs/transition_<duration>_seed<seed>/`. Existing run
folders are never overwritten: use a new `--output-dir` to repeat a run.
Each folder contains `config.json`, `returns.csv` (zero-based episode index,
return, swap probability), `figure.png`, and initial/switch/final checkpoints.
The animation command adds `lunar.gif` to the same folder. Its four segments
show the untrained policy, pre-transition policy with normal controls, that
same policy with fully swapped controls, and the final policy with fully
swapped controls. It does not show the gradual transition itself.

Example short end-to-end check (too short to learn good landings):

```bash
python legacy/old_scripts/reinforce_lunar.py --episodes 30 --switch 10 --transition-episodes 10 --output-dir runs/smoke
python legacy/old_scripts/animate_lunar.py --run-dir runs/smoke
open runs/smoke/figure.png
open runs/smoke/lunar.gif
```

For comparisons, keep seed, switch time, total episodes, and learning settings
fixed while varying transition duration. Repeat with several seeds before
making claims about which duration works best. Environment resets use
`seed + episode_index`; policy and remapping randomness are also seeded.
Other `reinforce_*.py` scripts still use constants at the top of each file.

### Rate of the reward shift (`four_booster`, 2landing task)

Two rates control the two-pad task: how often the good pad changes, and how long each change takes.

```bash
cd four_booster
python run.py --suite 2landing                                         # as before: instant swaps at 1/3 and 2/3
python run.py --suite 2landing --pad-ramp 500                          # same swaps, each spread over 500 episodes
python run.py --suite 2landing --pad-switch hazard --pad-hazard 0.002  # swap with probability 0.002 per episode
python run.py --suite 2landing --pad-switch hazard --pad-hazard 0.002 --pad-ramp 300 --pad-mode mix
python test_pad_shift.py                                               # checks, incl. defaults = old behaviour
```

- `--pad-switch never|at|every|hazard|random`: when the good pad changes. `hazard` is a constant chance per episode, the volatility manipulation used in human studies (Behrens et al. 2007).
- `--pad-ramp N`: episodes each change takes. `0` is the old instant swap.
- `--pad-mode blend|mix`: what happens mid-change. `blend` slides the pad reward (+100, +50, 0, -50, -100). `mix` keeps it at ±100 but shifts the odds of which pad pays, so the expected reward is the same as `blend` at every step and only the outcome distribution differs.

The env exposes this as `env.pad_scale` in [-1, 1] (+1: left pad good), with `env.good_pad` kept as its sign so older code still works. Defaults reproduce the old schedule exactly (checked in `test_pad_shift.py`). Details are in `four_booster/pad_shift.py`. `three_booster` is unchanged.

## Outputs

| Script | Writes |
|---|---|
| `reinforce_cartpole.py` | `checkpoints/cartpole_ckpt_{init,switch}.pt`, `checkpoints/reinforce_cartpole.pt`, `figures/cartpole_figure.png` |
| `reinforce_lunar.py` | `runs/transition_<duration>_seed<seed>/{ckpt_init.pt,ckpt_switch.pt,reinforce_lunar.pt,figure.png,returns.csv,config.json}` |
| `reinforce_lunar_reset.py` | `checkpoints/lunar_reset/{reset,noreset}_seed<seed>_{init,switch,final}.pt`, `figures/lunar_reset/{reset,noreset}_seed<seed>.png` |
| `animate_lunar.py` | `<run-dir>/lunar.gif` |
| `remap_lunar.py` | `checkpoints/remap_lunar/<tag>_{switch,final}.pt`, `figures/remap_lunar/<tag>.png`; `<tag>` = `seed<seed>[_all_trunklr<lr>][_entreset]` |
| `probe_plateau.py` | prints only |
