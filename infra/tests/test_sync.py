"""Unit tests for the three-way sync planner and manifest excludes.

Run: uv run --with pyyaml==6.0.2 python3 -m unittest discover -s infra/tests
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
import manifest  # noqa: E402
import sync  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_first_sync_copies_new_and_flags_differing_files(self):
        src = {"a.py": "1", "b.py": "2"}
        dst = {"b.py": "X", "c.py": "3"}
        p = sync.plan(src, dst, base={})
        self.assertEqual(p.copy, ["a.py"])
        self.assertEqual(p.conflicts, ["b.py"])          # exists on both, differs, no base
        self.assertEqual(p.dst_only_changes, ["c.py"])   # never deleted or overwritten
        self.assertEqual(p.delete, [])

    def test_source_edit_copies_destination_edit_is_kept(self):
        base = {"a.py": "1", "b.py": "2"}
        p = sync.plan({"a.py": "1b", "b.py": "2"}, {"a.py": "1", "b.py": "2r"}, base)
        self.assertEqual(p.copy, ["a.py"])
        self.assertEqual(p.dst_only_changes, ["b.py"])
        self.assertEqual(p.conflicts, [])

    def test_both_sides_edited_is_conflict(self):
        p = sync.plan({"a.py": "L"}, {"a.py": "R"}, {"a.py": "0"})
        self.assertEqual(p.conflicts, ["a.py"])
        self.assertTrue(not p.copy and not p.delete)

    def test_identical_edits_are_not_conflicts(self):
        p = sync.plan({"a.py": "N"}, {"a.py": "N"}, {"a.py": "0"})
        self.assertTrue(p.empty)

    def test_deletion_at_source_vs_edit_at_destination_is_conflict(self):
        p = sync.plan({}, {"a.py": "R"}, {"a.py": "0"})
        self.assertEqual(p.conflicts, ["a.py"])

    def test_deletion_at_source_with_untouched_destination_is_delete(self):
        p = sync.plan({}, {"a.py": "0"}, {"a.py": "0"})
        self.assertEqual(p.delete, ["a.py"])

    def test_new_base_keeps_pending_changes_visible(self):
        base = {"a.py": "1", "b.py": "2"}
        src = {"a.py": "1b", "b.py": "2"}
        dst = {"a.py": "1", "b.py": "2r"}
        after = sync.apply(dst, src, copied=["a.py"], deleted=[])
        nb = sync.new_base(src, after, base)
        self.assertEqual(nb, {"a.py": "1b", "b.py": "2"})
        # The remote-only edit is still reported on the next sync in either direction.
        self.assertEqual(sync.plan(src, after, nb).dst_only_changes, ["b.py"])
        self.assertEqual(sync.plan(after, src, nb).copy, ["b.py"])

    def test_skipped_delete_stays_pending(self):
        base = {"a.py": "0"}
        src, dst = {}, {"a.py": "0"}
        nb = sync.new_base(src, sync.apply(dst, src, [], []), base)
        self.assertEqual(sync.plan(src, dst, nb).delete, ["a.py"])


class ManifestTest(unittest.TestCase):
    def test_excludes_and_digests(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel in ["src/a.py", "runs/x/nn/m.pth", ".git/HEAD", "pkg/__pycache__/m.pyc",
                        "demonstration-baoding/0.npy", "sub/demonstration-keep.txt", "infra/config.yaml",
                        "model.pth", "assets/obj.urdf", "rl_games/configs/smac/runs/2c.yaml"]:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(rel)
            os.chmod(root / "src/a.py", 0o755)
            m = manifest.build(str(root), sync.DEFAULT_EXCLUDES)
            # Root-level runs/ is output; nested runs/ directories are source.
            self.assertEqual(sorted(m), ["assets/obj.urdf", "rl_games/configs/smac/runs/2c.yaml",
                                         "src/a.py", "sub/demonstration-keep.txt"])
            self.assertTrue(m["src/a.py"].endswith(":x"))
            os.chmod(root / "src/a.py", 0o644)
            self.assertNotEqual(manifest.build(str(root), sync.DEFAULT_EXCLUDES)["src/a.py"], m["src/a.py"])


if __name__ == "__main__":
    unittest.main()
