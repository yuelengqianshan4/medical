"""Accuracy runs on physical A6000s GPU 1. Never use this for speed comparisons."""
BUDGET = 72000
MAX_USED = 25000
THERMAL_LIMIT = 89


def permitted(free, used, temperature):
    return free >= BUDGET and 0 <= used <= MAX_USED and temperature < THERMAL_LIMIT


def self_test():
    assert permitted(72000, 25000, 88)
    assert permitted(94979, 2272, 85)
    assert not permitted(71999, 24000, 65)
    assert not permitted(73300, 25001, 65)
    assert not permitted(94979, 2272, 89)
