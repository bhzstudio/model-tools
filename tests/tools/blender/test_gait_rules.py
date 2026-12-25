"""Gait rule per rig family (#7): anim_check.check_gait passes the declared gait and fails it with the phases
shuffled on purpose, one test per family with a rule. Synthetic walk tracks (tail height per frame), no Blender."""
import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/blender"))

import anim_check as AC  # noqa: E402
import rig_families as RF  # noqa: E402

N, CYCLES, LIFT, GAME_H = 48, 2, 0.1, 1.0


def feet_tracks(phases):
    """foot -> height per frame: on the ground half of each cycle, lifted in a sine arc the other half."""
    t = CYCLES * np.arange(N) / N
    return {f: LIFT * np.maximum(0.0, np.sin(2 * np.pi * (t - p))) for f, p in phases.items()}


def _theta(u, down):
    """Stroke angle (0 = wing up, pi = down), the downstroke taking `down` of a beat (as hand_unit._flap_phase)."""
    b = u % 1.0
    return math.pi * b / down if b < down else math.pi * (1.0 + (b - down) / (1.0 - down))


def wing_tracks(down, lag):
    """wing1.upper / wing1.lower tail heights over CYCLES beats, the tip `lag` beats behind the root."""
    u = CYCLES * np.arange(N) / N
    return {"wing1.upper": np.array([math.cos(_theta(x, down)) for x in u]),
            "wing1.lower": 1.5 * np.array([math.cos(_theta(x - lag, down)) for x in u])}


class GaitRules(unittest.TestCase):
    def assert_gait(self, family, good, shuffled):
        ok, report = AC.check_gait(family, good, GAME_H)
        self.assertTrue(ok, report)
        ok, report = AC.check_gait(family, shuffled, GAME_H)
        self.assertFalse(ok, report)

    def test_biped_alternates(self):
        self.assert_gait("biped", feet_tracks(RF.GAITS["biped"]["feet"]),
                         feet_tracks({"foot.L": 0.0, "foot.R": 0.0}))

    def test_quadruped_trots_on_diagonals(self):
        feet = RF.GAITS["quadruped"]["feet"]
        pace = {**feet, "leg3.lower": feet["leg4.lower"], "leg4.lower": feet["leg3.lower"]}
        self.assert_gait("quadruped", feet_tracks(feet), feet_tracks(pace))

    def test_eight_legs_two_groups_with_lag(self):
        for family in ("spider", "spider_high"):
            feet = RF.GAITS[family]["feet"]
            backward = dict(zip(feet, reversed(list(feet.values()))))     # the in-group wave runs the other way
            self.assert_gait(family, feet_tracks(feet), feet_tracks(backward))

    def test_winged_downstroke_stronger_tip_lags(self):
        for family in ("bird", "bird_rider"):
            good = wing_tracks(0.4, 0.1)
            self.assert_gait(family, good, wing_tracks(0.4, -0.1))       # tip leads the root
            self.assert_gait(family, good, wing_tracks(0.5, 0.1))        # even down / up stroke

    def test_report_has_phase_per_foot_per_cycle(self):
        _, report = AC.check_gait("biped", feet_tracks(RF.GAITS["biped"]["feet"]), GAME_H)
        self.assertEqual({f: len(r["phases"]) for f, r in report["feet"].items()}, {"foot.L": CYCLES, "foot.R": CYCLES})

    def test_family_without_rule_is_listed_not_failed(self):
        ok, report = AC.check_gait("serpent", {}, GAME_H)
        self.assertTrue(ok)
        self.assertEqual(report, {"family": "serpent", "rule": None})

    def test_missing_tracks_fail_closed(self):
        for family in ("biped", "bird"):
            self.assertFalse(AC.check_gait(family, {}, GAME_H)[0])

    def test_rules_name_the_family_bones(self):
        for family, rule in RF.GAITS.items():
            self.assertLessEqual(set(AC.rule_bones(rule)), set(RF.bones(family)), family)


if __name__ == "__main__":
    unittest.main()
