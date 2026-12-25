import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools" / "ai_rig_pipeline"))
import unirig_to_family as U  # noqa: E402


def _b(name, parent, head, tail):
    return {"name": name, "parent": parent, "head": list(head), "tail": list(tail)}


def _synth_biped():
    return [
        _b("b0", None, (0, 0, 0.0), (0, 0, 0.1)),
        _b("b1", "b0", (0, 0, 0.1), (0, 0, 0.4)),
        _b("b2", "b1", (0, 0, 0.4), (0, 0, 0.7)),
        _b("b3", "b2", (0, 0, 0.7), (0, 0, 0.9)),
        _b("la0", "b2", (0.1, 0, 0.65), (0.25, 0, 0.6)),
        _b("la1", "la0", (0.25, 0, 0.6), (0.4, 0, 0.4)),
        _b("la2", "la1", (0.4, 0, 0.4), (0.5, 0, 0.25)),
        _b("lf1", "la2", (0.5, 0, 0.25), (0.55, 0, 0.18)),
        _b("lf2", "la2", (0.5, 0, 0.25), (0.55, 0.02, 0.18)),
        _b("ra0", "b2", (-0.1, 0, 0.65), (-0.25, 0, 0.6)),
        _b("ra1", "ra0", (-0.25, 0, 0.6), (-0.4, 0, 0.4)),
        _b("ra2", "ra1", (-0.4, 0, 0.4), (-0.5, 0, 0.25)),
        _b("ll0", "b0", (0.1, 0, -0.05), (0.12, 0, -0.35)),
        _b("ll1", "ll0", (0.12, 0, -0.35), (0.12, 0, -0.65)),
        _b("ll2", "ll1", (0.12, 0, -0.65), (0.12, 0.1, -0.7)),
        _b("rl0", "b0", (-0.1, 0, -0.05), (-0.12, 0, -0.35)),
        _b("rl1", "rl0", (-0.12, 0, -0.35), (-0.12, 0, -0.65)),
        _b("rl2", "rl1", (-0.12, 0, -0.65), (-0.12, 0.1, -0.7)),
    ]


def _synth_quadruped():
    return [
        _b("s1", None, (0, -0.3, 0.5), (0, 0.0, 0.55)),
        _b("s2", "s1", (0, 0.0, 0.55), (0, 0.4, 0.55)),
        _b("hd", "s2", (0, 0.4, 0.55), (0, 0.8, 0.65)),
        _b("t1", "s1", (0, -0.3, 0.5), (0, -0.6, 0.45)),
        _b("t2", "t1", (0, -0.6, 0.45), (0, -0.9, 0.4)),
        _b("fl0", "s2", (0.2, 0.35, 0.5), (0.22, 0.35, 0.25)),
        _b("fl1", "fl0", (0.22, 0.35, 0.25), (0.22, 0.35, 0.0)),
        _b("fr0", "s2", (-0.2, 0.35, 0.5), (-0.22, 0.35, 0.25)),
        _b("fr1", "fr0", (-0.22, 0.35, 0.25), (-0.22, 0.35, 0.0)),
        _b("bl0", "s1", (0.2, -0.3, 0.5), (0.22, -0.3, 0.25)),
        _b("bl1", "bl0", (0.22, -0.3, 0.25), (0.22, -0.3, 0.0)),
        _b("br0", "s1", (-0.2, -0.3, 0.5), (-0.22, -0.3, 0.25)),
        _b("br1", "br0", (-0.22, -0.3, 0.25), (-0.22, -0.3, 0.0)),
    ]


def _synth_spider():
    bones = [
        _b("bd", None, (0, 0, 0.5), (0, 0.1, 0.5)),
        _b("hd", "bd", (0, 0.1, 0.5), (0, 0.45, 0.48)),
        _b("ab", "bd", (0, -0.1, 0.5), (0, -0.6, 0.55)),
    ]
    for i in range(8):
        ang = (i + 0.5) * (2.0 * math.pi / 8.0)
        mx, my = math.cos(ang) * 0.6, math.sin(ang) * 0.6
        ex, ey = math.cos(ang) * 1.0, math.sin(ang) * 1.0
        bones.append(_b(f"l{i}u", "bd", (mx * 0.3, my * 0.3, 0.5), (mx, my, 0.3)))
        bones.append(_b(f"l{i}d", f"l{i}u", (mx, my, 0.3), (ex, ey, 0.0)))
    return bones


def _synth_bird():
    return [
        _b("s1", None, (0, -0.2, 0.8), (0, 0.1, 0.85)),
        _b("s2", "s1", (0, 0.1, 0.85), (0, 0.3, 0.9)),
        _b("n1", "s2", (0, 0.3, 0.9), (0, 0.4, 1.1)),
        _b("n2", "n1", (0, 0.4, 1.1), (0, 0.5, 1.3)),
        _b("hd", "n2", (0, 0.5, 1.3), (0, 0.75, 1.35)),
        _b("t1", "s1", (0, -0.2, 0.8), (0, -0.5, 0.75)),
        _b("t2", "t1", (0, -0.5, 0.75), (0, -0.8, 0.7)),
        _b("t3", "t2", (0, -0.8, 0.7), (0, -1.1, 0.65)),
        _b("wl0", "s2", (0.2, 0.15, 0.9), (0.8, 0.1, 1.1)),
        _b("wl1", "wl0", (0.8, 0.1, 1.1), (1.4, -0.1, 1.0)),
        _b("wr0", "s2", (-0.2, 0.15, 0.9), (-0.8, 0.1, 1.1)),
        _b("wr1", "wr0", (-0.8, 0.1, 1.1), (-1.4, -0.1, 1.0)),
        _b("ll0", "s1", (0.15, 0.0, 0.75), (0.15, 0.0, 0.4)),
        _b("ll1", "ll0", (0.15, 0.0, 0.4), (0.15, 0.05, 0.0)),
        _b("lr0", "s1", (-0.15, 0.0, 0.75), (-0.15, 0.0, 0.4)),
        _b("lr1", "lr0", (-0.15, 0.0, 0.4), (-0.15, 0.05, 0.0)),
    ]


class UnirigToFamilyTests(unittest.TestCase):
    def test_biped_collapses_fingers(self):
        rep = U.map_biped(_synth_biped(), max_bones=32)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["kept_bones"], 13)
        self.assertEqual(rep["mapping"]["lf1"], "forearm.L")
        self.assertEqual(rep["mapping"]["lf2"], "forearm.L")

    def test_quadruped_spider_bird(self):
        q = U.map_quadruped(_synth_quadruped(), max_bones=32)
        self.assertTrue(q["ok"], q)
        self.assertEqual(q["kept_bones"], 13)
        s = U.map_spider(_synth_spider(), max_bones=32)
        self.assertTrue(s["ok"], s)
        self.assertEqual(s["kept_bones"], 19)
        b = U.map_bird(_synth_bird(), max_bones=32)
        self.assertTrue(b["ok"], b)
        self.assertEqual(b["kept_bones"], 16)

    def test_collapse_weights_merges_and_renormalizes(self):
        rep = U.map_biped(_synth_biped(), max_bones=32)
        w = U.collapse_weights([{"la2": 0.2, "lf1": 0.3, "lf2": 0.1, "la1": 0.2}], rep["mapping"])
        self.assertAlmostEqual(w[0]["forearm.L"], 0.75)
        self.assertAlmostEqual(w[0]["arm.L"], 0.25)
        self.assertAlmostEqual(sum(w[0].values()), 1.0)
        with self.assertRaises(ValueError):
            U.collapse_weights([{"unknown": 1.0}], rep["mapping"])

    def test_fails_closed_on_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty.json"
            empty.write_text(json.dumps({"bones": []}))
            self.assertNotEqual(U.main([str(empty)]), 0)
            self.assertNotEqual(U.main([str(Path(d) / "missing.json")]), 0)


if __name__ == "__main__":
    unittest.main()
