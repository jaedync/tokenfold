"""Fix guards: deterministic ast-grep slop ratchet for Tokenfold.

The check command comes from the fix-guards package; this repository keeps only
its config and baseline in lint/fix-guards/. A missing command fails here with
the install line.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL = "uv tool install -e ~/dev/fix-guards"
LIMIT_S = 600


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    local = Path.home() / ".local" / "bin" / name
    if local.is_file():
        return str(local)
    raise AssertionError(f"{name} is not installed. Install it with: {INSTALL}")


class FixGuardsTest(unittest.TestCase):
    def test_no_new_fix_guard_sites(self):
        proc = subprocess.run(
            [_tool("fixguard"), "--root", str(ROOT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=LIMIT_S,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_ratchet_rejects_new_violation(self):
        """Bite test: a deliberate violation above baseline must fail exit 1."""
        tool = _tool("fixguard")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dst = tmp_root / "lint" / "fix-guards"
            shutil.copytree(ROOT / "lint" / "fix-guards", dst)
            # Zero out baseline counts in the scratch copy so one new site bites.
            baseline_path = dst / "baseline.json"
            baseline = json.loads(baseline_path.read_text())
            for rule_id in list(baseline["rules"]):
                baseline["rules"][rule_id] = {}
            baseline_path.write_text(json.dumps(baseline, indent=2) + "\n")

            (tmp_root / "deliberate_slop.py").write_text(
                "def swallow(fn):\n"
                "    try:\n"
                "        return fn()\n"
                "    except Exception:\n"
                "        pass\n"
            )
            proc = subprocess.run(
                [tool, "--root", str(tmp_root)],
                cwd=tmp_root,
                capture_output=True,
                text=True,
                timeout=LIMIT_S,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            combined = proc.stdout + proc.stderr
            self.assertIn("py-except-pass", combined)
            self.assertIn("deliberate_slop.py", combined)


if __name__ == "__main__":
    unittest.main()
