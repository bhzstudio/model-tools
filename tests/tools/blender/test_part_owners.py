"""Synthetic unit tests for tools/blender/part_owners.py (issue #4).

Covers parts.json ownership validation (skin | socket | pinned), GLB integration
via tools/glb_summary.py, common scale/origin staging metadata, computed socket
fitting (handle axis, grip axis, tip), and fail-closed CLI exit codes.
"""
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/blender"))

import part_owners as PO  # noqa: E402


def _make_glb(path, mesh_names, joint_names):
    """Write a minimal valid glTF 2.0 binary (.glb) with named meshes and skin joints."""
    nodes = [{"name": j} for j in joint_names]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": [
            {"name": m, "primitives": [{"attributes": {"POSITION": 0}}]}
            for m in mesh_names
        ],
        "accessors": [{"count": 3, "type": "VEC3", "componentType": 5126}],
    }
    if joint_names:
        doc["skins"] = [{"name": "rig", "joints": list(range(len(joint_names)))}]
    raw = json.dumps(doc).encode("utf-8")
    pad = (4 - len(raw) % 4) % 4
    chunk = raw + b" " * pad
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(chunk))
    chunk_hdr = struct.pack("<I4s", len(chunk), b"JSON")
    pathlib.Path(path).write_bytes(header + chunk_hdr + chunk)


def _pilot_parts():
    return [
        {"name": "body", "mesh": "body_mesh", "owner": "skin"},
        {"name": "helmet", "mesh": "helmet_mesh", "owner": "socket", "bone": "head"},
        {"name": "sword", "mesh": "sword_mesh", "owner": "socket", "bone": "forearm.R"},
        {"name": "cloak", "mesh": "cloak_mesh", "owner": "pinned", "bone": "spine"},
    ]


class ValidateManifestTests(unittest.TestCase):
    def test_valid_pilot_unit_passes(self):
        doc = PO.stage_parts("pilot", _pilot_parts(), source="segmented", scale=1.0, origin=(0, 0, 0))
        meshes = ["body_mesh", "helmet_mesh", "sword_mesh", "cloak_mesh"]
        bones = ["root", "pelvis", "spine", "head", "forearm.R"]
        self.assertEqual(PO.validate_manifest(doc, meshes, bones), [])

    def test_missing_and_unassigned_meshes_fail(self):
        doc = PO.stage_parts("pilot", _pilot_parts())
        errors = PO.validate_manifest(doc, ["body_mesh", "helmet_mesh", "sword_mesh", "extra_mesh"], ["head", "forearm.R", "spine"])
        joined = "\n".join(errors)
        self.assertIn("extra_mesh", joined)
        self.assertIn("cloak_mesh", joined)

    def test_duplicate_mesh_assignment_fails(self):
        parts = _pilot_parts()
        parts[2]["mesh"] = "helmet_mesh"
        doc = {"parts": parts}
        errors = PO.validate_manifest(doc, ["body_mesh", "helmet_mesh", "cloak_mesh"], ["head", "forearm.R", "spine"])
        self.assertTrue(any("duplicate mesh" in e for e in errors))

    def test_invalid_owner_and_missing_bone_fail(self):
        doc = {
            "parts": [
                {"name": "body", "mesh": "body_mesh", "owner": "floating"},
                {"name": "helmet", "mesh": "helmet_mesh", "owner": "socket", "bone": "nope"},
                {"name": "cloak", "mesh": "cloak_mesh", "owner": "pinned"},
            ]
        }
        errors = PO.validate_manifest(doc, ["body_mesh", "helmet_mesh", "cloak_mesh"], ["head", "spine"])
        joined = "\n".join(errors)
        self.assertIn("owner", joined)
        self.assertIn("nope", joined)
        self.assertIn("pinned part requires", joined)

    def test_malformed_manifest_fails_closed(self):
        self.assertTrue(PO.validate_manifest([], ["m"], ["b"]))
        self.assertTrue(PO.validate_manifest({}, ["m"], ["b"]))
        self.assertTrue(PO.validate_manifest({"parts": []}, ["m"], ["b"]))


class StagingTests(unittest.TestCase):
    def test_common_scale_and_origin_preserved(self):
        doc = PO.stage_parts(
            "hfoo",
            _pilot_parts(),
            source="per_image",
            scale=2.5,
            origin=(0.0, 0.1, -0.2),
            rig="biped",
        )
        plan = PO.build_stage_plan(doc)
        self.assertEqual(len(plan), 4)
        for rec in plan:
            self.assertEqual(rec["source"], "per_image")
            self.assertAlmostEqual(rec["scale"], 2.5)
            self.assertEqual(rec["origin"], [0.0, 0.1, -0.2])

    def test_drift_or_bad_scale_rejected(self):
        with self.assertRaises(ValueError):
            PO.stage_parts("hfoo", _pilot_parts(), scale=0.0)
        doc = PO.stage_parts("hfoo", _pilot_parts(), scale=1.0, origin=(0, 0, 0))
        doc["parts"][1]["scale"] = 1.5
        with self.assertRaises(ValueError):
            PO.build_stage_plan(doc)


class SocketFitTests(unittest.TestCase):
    def test_orthogonal_axes_align_and_place_grip(self):
        fit = PO.compute_socket_fit(
            grip_point=(1.0, 2.0, 3.0),
            grip_axis=(0.0, 0.0, 1.0),
            handle_start=(0.0, 0.0, 0.0),
            handle_tip=(0.0, 2.0, 0.0),
            grip_offset=0.25,
        )
        self.assertAlmostEqual(fit["alignment_deg"], 0.0, places=5)
        self.assertAlmostEqual(fit["length"], 2.0, places=5)
        grip_world = PO.apply_socket_transform((0.0, 0.25, 0.0), fit)
        tip_world = PO.apply_socket_transform((0.0, 2.0, 0.0), fit)
        for a, b in zip(grip_world, (1.0, 2.0, 3.0)):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(tip_world, (1.0, 2.0, 4.75)):
            self.assertAlmostEqual(a, b, places=5)

    def test_parallel_and_antiparallel_axes(self):
        same = PO.compute_socket_fit((0, 0, 0), (0, 1, 0), (0, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(same["alignment_deg"], 0.0, places=5)
        flip = PO.compute_socket_fit((0, 0, 0), (0, -1, 0), (0, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(flip["alignment_deg"], 0.0, places=5)
        self.assertAlmostEqual(flip["tip"][1], -1.0, places=5)

    def test_zero_length_axis_raises(self):
        with self.assertRaises(ValueError):
            PO.compute_socket_fit((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0))
        with self.assertRaises(ValueError):
            PO.compute_socket_fit((0, 0, 0), (0, 1, 0), (1, 1, 1), (1, 1, 1))


class GlbAndCliTests(unittest.TestCase):
    def test_cli_validate_pass_fail_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = pathlib.Path(tmp)
            glb = t / "pilot.glb"
            parts_ok = t / "parts_ok.json"
            parts_bad = t / "parts_bad.json"
            _make_glb(glb, ["body_mesh", "helmet_mesh", "sword_mesh", "cloak_mesh"], ["root", "spine", "head", "forearm.R"])
            parts_ok.write_text(json.dumps(PO.stage_parts("pilot", _pilot_parts())))
            bad_doc = PO.stage_parts("pilot", _pilot_parts())
            bad_doc["parts"][1]["bone"] = "missing_bone"
            parts_bad.write_text(json.dumps(bad_doc))

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(PO.main(["validate", str(parts_ok), str(glb)]), 0)
                self.assertEqual(PO.main(["validate", str(parts_bad), str(glb)]), 1)
                self.assertEqual(PO.main(["validate", str(t / "none.json"), str(glb)]), 2)

    def test_cli_fit_outputs_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = PO.main([
                "fit",
                "--grip", "0,1,0",
                "--grip-axis", "0,0,1",
                "--handle-start", "0,0,0",
                "--handle-tip", "0,1.5,0",
            ])
        self.assertEqual(code, 0)
        fit = json.loads(buf.getvalue())
        self.assertAlmostEqual(fit["alignment_deg"], 0.0, places=5)
        self.assertAlmostEqual(fit["tip"][2], 1.5, places=5)


if __name__ == "__main__":
    unittest.main()
