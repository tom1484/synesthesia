"""Unit tests for `gpu gcs-setup`: the owner's full setup and a collaborator's --key-only.
gcloud is faked; no network.

Run: uv run --with pyyaml==6.0.2 python3 -m unittest discover -s infra/tests
"""
import argparse
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
import gpu_cli  # noqa: E402

SA = "mlinfra-instances@proj-1.iam.gserviceaccount.com"


class FakeGcloud:
    """Records gcloud calls. `fail` lists command prefixes that exit 1."""

    def __init__(self, fail=()):
        self.calls, self.fail = [], [tuple(f) for f in fail]

    def __call__(self, cmd, check=True, capture=False, input=None, env=None):
        self.calls.append(cmd)
        code = 1 if any(tuple(cmd[:len(f)]) == f for f in self.fail) else 0
        if code == 0 and cmd[:5] == ["gcloud", "iam", "service-accounts", "keys", "create"]:
            Path(cmd[5]).write_text(json.dumps({"private_key_id": "abc123", "private_key": "x"}))
        if check and code:
            gpu_cli.die(f"command failed: {cmd}")
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="")

    def ran(self, *prefix):
        return any(tuple(c[:len(prefix)]) == prefix for c in self.calls)


class GcsSetupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.key = Path(self.tmp.name) / "sa.json"
        self.cfg = copy.deepcopy(gpu_cli.DEFAULTS)
        self.cfg["gcs"].update(bucket="b1", project="proj-1", prefix="p", key_file=str(self.key))
        self._run = gpu_cli.run

    def tearDown(self):
        gpu_cli.run = self._run
        self.tmp.cleanup()

    def setup(self, fake, key_only, gcp_project=None):
        gpu_cli.run = fake
        with redirect_stderr(StringIO()) as err:
            gpu_cli.cmd_gcs_setup(self.cfg, argparse.Namespace(gcp_project=gcp_project, key_only=key_only))
        return err.getvalue()

    def test_key_only_writes_a_key_and_touches_nothing_else(self):
        fake = FakeGcloud()
        out = self.setup(fake, key_only=True)
        self.assertTrue(fake.ran("gcloud", "storage", "ls", "gs://b1"))
        self.assertTrue(fake.ran("gcloud", "iam", "service-accounts", "keys", "create", str(self.key),
                                 f"--iam-account={SA}"))
        for owner_only in [("gcloud", "storage", "buckets"), ("gcloud", "iam", "service-accounts", "create"),
                           ("gcloud", "iam", "service-accounts", "describe"), ("gcloud", "storage", "cp")]:
            self.assertFalse(fake.ran(*owner_only), owner_only)
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        self.assertIn("abc123", out)

    def test_key_only_without_bucket_access_stops_before_making_a_key(self):
        fake = FakeGcloud(fail=[("gcloud", "storage", "ls")])
        with self.assertRaises(SystemExit):
            self.setup(fake, key_only=True)
        self.assertFalse(fake.ran("gcloud", "iam", "service-accounts", "keys", "create"))

    def test_key_only_without_key_permission_points_to_the_owner(self):
        fake = FakeGcloud(fail=[("gcloud", "iam", "service-accounts", "keys", "create")])
        gpu_cli.run = fake
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            gpu_cli.cmd_gcs_setup(self.cfg, argparse.Namespace(gcp_project=None, key_only=True))
        self.assertIn("roles/iam.serviceAccountKeyAdmin", err.getvalue())

    def test_existing_key_is_kept(self):
        self.key.write_text(json.dumps({"private_key_id": "old"}))
        fake = FakeGcloud()
        out = self.setup(fake, key_only=True)
        self.assertFalse(fake.ran("gcloud", "iam", "service-accounts", "keys", "create"))
        self.assertIn("old", out)

    def test_owner_setup_binds_the_bucket_and_writes_a_key(self):
        fake = FakeGcloud(fail=[("gcloud", "storage", "buckets", "describe")])   # bucket missing
        self.setup(fake, key_only=False)
        self.assertTrue(fake.ran("gcloud", "storage", "buckets", "create", "gs://b1"))
        self.assertTrue(fake.ran("gcloud", "storage", "buckets", "add-iam-policy-binding", "gs://b1",
                                 f"--member=serviceAccount:{SA}"))
        self.assertTrue(fake.ran("gcloud", "iam", "service-accounts", "keys", "create"))

    def test_flag_overrides_configured_project(self):
        fake = FakeGcloud()
        self.setup(fake, key_only=True, gcp_project="other")
        self.assertTrue(fake.ran("gcloud", "iam", "service-accounts", "keys", "create", str(self.key),
                                 "--iam-account=mlinfra-instances@other.iam.gserviceaccount.com"))

    def test_no_project_anywhere_stops(self):
        self.cfg["gcs"]["project"] = None
        fake = FakeGcloud()   # `gcloud config get-value project` prints nothing
        with self.assertRaises(SystemExit):
            self.setup(fake, key_only=True)
        self.assertFalse(fake.ran("gcloud", "iam", "service-accounts", "keys", "create"))


if __name__ == "__main__":
    unittest.main()
