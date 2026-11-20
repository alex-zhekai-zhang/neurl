"""How fast the 2landing reward shifts between pads: when shifts happen, and how long each one takes.

The env's pad_scale sets the reward for landing on each pad: +PAD_REWARD * pad_scale on the left pad,
-PAD_REWARD * pad_scale on the right. +1 means the left pad is good, -1 the right pad.
PadShift decides pad_scale for every episode from two rates:

    when    how often the good pad changes ("switch")
              "never"   never
              "at"      at each fraction of training in `at`
              "every"   every `every` episodes
              "hazard"  with probability `hazard` per episode (a Poisson rate of change: Behrens et al. 2007)
              "random"  a fresh coin flip each episode (the old behaviour, same as "hazard" with 0.5, no ramp)
    how     how long each change takes ("ramp"): 0 swaps the pads at once, as before; N > 0 slides
            pad_scale linearly from where it is to the new pad over N episodes. A new change during a
            ramp starts a fresh ramp from the current value, so changes can overlap but never jump.

The env's pad_mode decides what an in-between pad_scale means:
    "blend"   the reward itself slides: on the left pad it pays 100 * pad_scale, e.g. +50 halfway.
    "mix"     each episode one pad is good, the left with probability (1 + pad_scale) / 2, and pays the
              full +-100. Same expected reward as "blend" at every step, but only the odds move.

This file has no Box2D dependency, so the schedule can be tested and reused on its own.
"""
import random

SWITCH_MODES = ("never", "at", "every", "hazard", "random")


class PadShift:
    def __init__(self, episodes, start="left", switch="at", at=(1 / 3, 2 / 3), every=1500, hazard=0.0,
                 ramp=0, seed=0):
        if switch not in SWITCH_MODES:
            raise ValueError(f"unknown switch {switch!r}, expected one of {SWITCH_MODES}")
        if start not in ("left", "right"):
            raise ValueError(f"start must be 'left' or 'right', got {start!r}")
        if not 0.0 <= hazard <= 1.0:
            raise ValueError(f"hazard must be in [0, 1], got {hazard}")
        if ramp < 0:
            raise ValueError(f"ramp must be >= 0, got {ramp}")
        if switch == "random" and ramp:
            raise ValueError("switch='random' draws a fresh pad every episode, so there is nothing to ramp")
        self.switch, self.every, self.hazard, self.ramp = switch, every, hazard, ramp
        self.at_episodes = sorted(int(f * episodes) for f in at)
        self.rng = random.Random(seed)
        self.target = 1.0 if start == "left" else -1.0  # the pad being moved towards
        self.scale = self.target
        self.ramp_from, self.ramp_start = self.scale, None
        self.next_episode = 0

    def __call__(self, episode):
        """pad_scale for this episode, and a message if a shift starts or ends on it (else None).

        Call once per episode, in order: "hazard" and "random" draw from their own seeded generator.
        """
        if episode != self.next_episode:
            raise ValueError(f"PadShift must be called for episodes in order: expected {self.next_episode}, got {episode}")
        self.next_episode += 1

        if self.switch == "random":
            self.scale = self.target = self.rng.choice((1.0, -1.0))
            return self.scale, None

        messages = []
        if self._changes_at(episode):
            self.target = -self.target
            self.ramp_from, self.ramp_start = self.scale, episode
            pad = "left" if self.target > 0 else "right"
            messages.append(f"good pad -> {pad}" + (f" over {self.ramp} episodes" if self.ramp else ""))

        if self.ramp_start is not None:
            # the first ramp episode is already one step in, so the pad has fully moved after `ramp` episodes
            w = min((episode - self.ramp_start + 1) / self.ramp, 1.0) if self.ramp else 1.0
            self.scale = self.ramp_from + w * (self.target - self.ramp_from)
            if w >= 1.0:
                self.scale, self.ramp_start = self.target, None
                if self.ramp:
                    messages.append("shift complete")
        return self.scale, "; ".join(messages) or None

    def _changes_at(self, episode):
        if self.switch == "never":
            return False
        if self.switch == "at":
            # same as the old swap count: a fraction listed twice cancels out, a fraction of 0 flips at once
            return self.at_episodes.count(episode) % 2 == 1
        if self.switch == "every":
            return episode > 0 and episode % self.every == 0
        return self.rng.random() < self.hazard  # "hazard"
