"""Checks for pad_shift.py and the pad_scale / pad_mode options in lunar_2landing.py. Run: python test_pad_shift.py"""
import random

import numpy as np

from lunar_2landing import PAD_REWARD, LunarLander
from pad_shift import PadShift

EPISODES = 9000


def old_good_pad(episodes, switch, at=(1 / 3, 2 / 3), every=1500, seed=0, start="left"):
    """run.py's schedule before this change, kept here to prove the defaults reproduce it."""
    other = {"left": "right", "right": "left"}
    rng = random.Random(seed)
    out = []
    for episode in range(episodes):
        if switch == "never":
            out.append(start)
        elif switch == "random":
            out.append(rng.choice(("left", "right")))
        else:
            swaps = sum(episode >= int(f * episodes) for f in at) if switch == "at" else episode // every
            out.append(start if swaps % 2 == 0 else other[start])
    return out


def scales(shift, episodes=EPISODES):
    return [shift(e)[0] for e in range(episodes)]


def test_no_ramp_reproduces_the_old_schedule_exactly():
    for switch in ("never", "at", "every", "random"):
        for start in ("left", "right"):
            new = ["left" if s > 0 else "right" for s in scales(PadShift(EPISODES, start=start, switch=switch))]
            assert new == old_good_pad(EPISODES, switch, start=start), switch


def test_ramp_slides_linearly_and_lands_on_the_other_pad():
    shift = PadShift(EPISODES, switch="at", at=(0.5,), ramp=100)
    s = np.array(scales(shift))
    c = EPISODES // 2
    assert np.all(s[:c] == 1.0)
    assert np.allclose(np.diff(s[c - 1:c + 100]), -2 / 100)  # +1 to -1 in exactly 100 equal steps
    assert s[c + 99] == -1.0 and np.all(s[c + 99:] == -1.0)


def test_messages_mark_the_start_and_end_of_a_ramp():
    shift = PadShift(1000, switch="at", at=(0.5,), ramp=10)
    msgs = {e: m for e in range(1000) if (m := shift(e)[1])}
    assert msgs == {500: "good pad -> right over 10 episodes", 509: "shift complete"}


def test_a_change_during_a_ramp_turns_around_without_jumping():
    shift = PadShift(EPISODES, switch="every", every=50, ramp=200)  # changes 4x faster than a ramp finishes
    s = np.array(scales(shift))
    assert np.abs(np.diff(s)).max() <= 2 / 200 + 1e-12
    assert s.min() > -1.0  # it keeps turning back before ever reaching the right pad


def test_hazard_sets_the_expected_number_of_swaps():
    for hazard in (0.0, 0.001, 0.01):
        swaps = [np.sum(np.diff(scales(PadShift(EPISODES, switch="hazard", hazard=hazard, seed=s))) != 0) for s in range(20)]
        assert abs(np.mean(swaps) - hazard * EPISODES) <= max(4 * np.sqrt(hazard * EPISODES / 20), 1e-9)


def test_schedules_are_reproducible_from_the_seed():
    a = scales(PadShift(EPISODES, switch="hazard", hazard=0.01, ramp=30, seed=3))
    b = scales(PadShift(EPISODES, switch="hazard", hazard=0.01, ramp=30, seed=3))
    c = scales(PadShift(EPISODES, switch="hazard", hazard=0.01, ramp=30, seed=4))
    assert a == b and a != c


def test_episodes_must_come_in_order():
    shift = PadShift(100, switch="hazard", hazard=0.5)
    shift(0)
    try:
        shift(5)
    except ValueError:
        return
    raise AssertionError("skipping an episode should raise")


def land_on(env, pad):
    """Put the lander at rest on `pad` and take one step; returns that step's reward."""
    x1, x2 = env.pads[pad]
    dx = (x1 + x2) / 2 - env.lander.position.x
    for body in [env.lander, *env.legs]:  # move the legs too, so the joints don't pull it awake again
        body.position = (body.position.x + dx, body.position.y)
        body.awake = False
    _, r, terminated, _, _ = env.step(np.zeros(env.action_space.shape))
    assert terminated
    return r


def test_good_pad_and_pad_scale_agree():
    env = LunarLander(continuous=True)
    env.good_pad = "right"
    assert env.pad_scale == -1.0
    env.pad_scale = 0.3
    assert env.good_pad == "left"
    env.pad_scale = 0.0
    assert env.good_pad is None


def test_blend_pays_a_fraction_of_the_pad_reward():
    env = LunarLander(continuous=True)
    for scale in (1.0, 0.5, -0.25, -1.0):
        env.pad_scale = scale
        env.reset(seed=0)
        assert np.isclose(land_on(env, "left"), PAD_REWARD * scale)
        env.reset(seed=0)
        assert np.isclose(land_on(env, "right"), -PAD_REWARD * scale)


def test_mix_shifts_the_odds_not_the_size_of_the_reward():
    env = LunarLander(continuous=True)
    env.pad_mode, env.pad_scale = "mix", 0.5
    env.reset(seed=0)
    paid = []
    for _ in range(2000):
        env.reset()
        paid.append(land_on(env, "left"))
    paid = np.array(paid)
    assert set(np.unique(paid)) == {-PAD_REWARD, PAD_REWARD}
    assert abs((paid > 0).mean() - 0.75) < 0.04  # (1 + 0.5) / 2
    assert abs(paid.mean() - PAD_REWARD * 0.5) < 8  # same expected reward as blend


def test_full_scale_leaves_the_world_untouched():
    """At +-1 neither mode draws anything, so terrain and starting push match the plain env."""
    plain, mixed = LunarLander(continuous=True), LunarLander(continuous=True)
    mixed.pad_mode = "mix"
    for seed in range(5):
        a, _ = plain.reset(seed=seed)
        b, _ = mixed.reset(seed=seed)
        assert np.array_equal(a, b) and plain.sky_polys == mixed.sky_polys
        assert mixed.episode_left_good is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
