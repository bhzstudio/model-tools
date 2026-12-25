"""Synthetic tests for tools/improve_dispatch.py --record gate (#8)."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/improve_dispatch.py"
TEMPLATE = ROOT / "tasks/polish-record.md"


def _run_record(path):
    return subprocess.run(
        [sys.executable, str(TOOL), "--record", str(path)],
        capture_output=True,
        text=True,
    )


class TestImproveDispatchRecord(unittest.TestCase):
    def test_missing_file_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_record(pathlib.Path(tmp) / "nope.md")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not found", proc.stderr)

    def test_missing_section_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = pathlib.Path(tmp) / "rec.md"
            rec.write_text("# Polish Record\n\n## Target\nfoot slides\n", encoding="utf-8")
            proc = _run_record(rec)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing", proc.stderr)

    def test_empty_and_placeholder_exit_1(self):
        samples = [
            "## Acceptance criteria\n\n",
            "## Acceptance criteria\n- [ ] <TODO: concrete check>\n",
            "## Critério de aceite\n- TBD\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, text in enumerate(samples):
                rec = pathlib.Path(tmp) / f"rec{i}.md"
                rec.write_text(text, encoding="utf-8")
                proc = _run_record(rec)
                self.assertEqual(proc.returncode, 1, msg=f"sample {i}: {proc.stderr}")

    def test_template_itself_exits_1(self):
        proc = _run_record(TEMPLATE)
        self.assertEqual(proc.returncode, 1)

    def test_filled_record_exits_0(self):
        text = (
            "# Polish Record\n\n"
            "## Acceptance criteria\n"
            "- [ ] `anim_gate.py --max-slide-cm 2` exits 0 on walk clip.\n"
            "- [ ] Side strip in `motion_preview.py` shows planted heel fixed across stance frames.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            rec = pathlib.Path(tmp) / "filled.md"
            rec.write_text(text, encoding="utf-8")
            proc = _run_record(rec)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
