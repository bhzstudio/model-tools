"""Motion preview (#6): contact and recover come from the clip's markers, the strips and the mosaic hold the four frames
from the five cameras, --before pairs an earlier run, missing input exits 1, and two runs on one GLB give the same bytes."""
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ai_rig_pipeline"))

import motion_preview as MP  # noqa: E402

TOOL = ROOT / "tools/ai_rig_pipeline/motion_preview.py"
CAMS = ["threequarter", "side", "back", "low", "game"]
KEYS = ["neutral", "widest", "contact", "recover"]
PX = 32


def glb(path, animations):
    body = json.dumps({"asset": {"version": "2.0"}, "animations": animations}).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


def frames(folder):
    """What motion_frames.py writes: one PNG per camera and key, and frames.json."""
    folder.mkdir(parents=True)
    for i, cam in enumerate(CAMS):
        for j, key in enumerate(KEYS):
            Image.new("RGB", (PX, PX), (40 * i, 50 * j, 90)).save(folder / f"{cam}_{key}.png")
    meta = {"clip": "walk", "cameras": CAMS, "keys": KEYS, "source": "body height",
            "frames": {"neutral": None, "widest": 3, "contact": 0, "recover": 6}}
    (folder / "frames.json").write_text(json.dumps(meta))
    return folder


class Markers(unittest.TestCase):
    def test_contact_and_recover_come_from_the_clip_extras(self):
        mark = {"contact_frame": 9, "recover_frame": 14, "frames": 24, "fps": 24.0}
        doc = {"animations": [{"name": "walk"}, {"name": "attack", "extras": mark}]}
        self.assertEqual(MP.markers(doc, "attack"), (9, 14))
        self.assertEqual(MP.markers(doc, "walk"), (-1, -1))

    def test_a_clip_the_file_lacks_is_an_error(self):
        with self.assertRaises(ValueError):
            MP.markers({"animations": [{"name": "walk"}]}, "attack")


class Compose(unittest.TestCase):
    def test_mosaic_holds_four_frames_from_five_cameras_and_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            src = frames(out / "frames")
            MP.compose(src, out)
            first = {p.name: p.read_bytes() for p in out.glob("*.png")}
            MP.compose(src, out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.glob("*.png")})
            self.assertEqual(set(first), {f"strip_{c}.png" for c in CAMS} | {"mosaic.png"})
            cell = PX + 16                                       # review_pack.labelled adds a 16 px caption
            strip = Image.open(out / "strip_side.png")
            self.assertEqual(strip.size, (4 * PX + 3 * 6, cell))
            mosaic = Image.open(out / "mosaic.png")
            self.assertEqual(mosaic.size, (strip.width, 5 * (cell + 16) + 4 * 8))
            # the 'game' strip's 'recover' cell is the last camera's last frame
            self.assertEqual(mosaic.getpixel((3 * (PX + 6) + PX // 2, mosaic.height - PX // 2)), (160, 150, 90))

    def test_before_puts_the_earlier_strip_left_of_this_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = pathlib.Path(tmp, "old"), pathlib.Path(tmp, "new")
            MP.compose(frames(old / "frames"), old)
            MP.compose(frames(new / "frames"), new, old)
            pair = Image.open(new / "before_after_side.png")
            self.assertEqual(pair.width, 2 * Image.open(new / "strip_side.png").width + 6)
            self.assertTrue((new / "before_after.png").is_file())

    def test_a_missing_earlier_strip_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            with self.assertRaises(OSError):
                MP.compose(frames(out / "frames"), out, out / "nothing")


class FailsClosed(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)

    def test_not_gltf_and_unknown_clip_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp, "bad.glb")
            bad.write_bytes(b"not a glb")
            good = glb(pathlib.Path(tmp, "unit.glb"), [{"name": "walk"}])
            for path, clip in ((bad, "walk"), (good, "attack"), (pathlib.Path(tmp, "none.glb"), "walk")):
                self.assertEqual(self.run_tool(path, clip, pathlib.Path(tmp, "out")).returncode, 1, (path, clip))


UNIT = ROOT / "tools/blender/units/n02Z.py"     # a hand unit with a walk clip (built the same way in test_hand_unit)


@unittest.skipUnless(os.environ.get("SLOW") and shutil.which("blender"), "SLOW=1: Blender, ~60 s")
class Blender(unittest.TestCase):
    def test_two_runs_on_one_walk_give_the_same_bytes_without_a_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            model = tmp / "unit.glb"
            subprocess.run(["blender", "-b", "--factory-startup", "-P", str(UNIT), "--", str(model)],
                           capture_output=True, check=True)
            runs = [tmp / "a", tmp / "b"]
            for out in runs:
                subprocess.run([sys.executable, str(TOOL), str(model), "walk", str(out), "--px", "96"], check=True)
            pngs = sorted(p.relative_to(runs[0]) for p in runs[0].rglob("*.png"))
            self.assertEqual(len(pngs), 5 * 4 + 5 + 1)
            for rel in pngs:
                self.assertEqual((runs[0] / rel).read_bytes(), (runs[1] / rel).read_bytes(), rel)
            meta = json.loads((runs[0] / "frames/frames.json").read_text())
            self.assertEqual((meta["cameras"], meta["keys"]), (CAMS, KEYS))
            subprocess.run([sys.executable, str(TOOL), str(model), "walk", str(tmp / "c"), "--px", "96",
                            "--before", str(runs[0])], check=True)
            self.assertTrue((tmp / "c/before_after.png").is_file())


if __name__ == "__main__":
    unittest.main()
