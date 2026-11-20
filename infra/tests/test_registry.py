"""Registry updates from concurrent `gpu` processes must not drop each other's entries.

Run: uv run --with pyyaml==6.0.2 python3 -m unittest discover -s infra/tests
"""
import multiprocessing as mp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
import gpu_cli  # noqa: E402


def _launch_like(state, alias, n):
    # What `gpu launch` does: several updates to its own entry over time.
    with mock.patch.object(gpu_cli, "STATE", Path(state)), \
         mock.patch.object(gpu_cli, "REGISTRY", Path(state) / "instances.json"), \
         mock.patch.object(gpu_cli, "write_ssh_config", lambda reg: None):
        entry = {"backend": "vast", "id": n}
        for i in range(30):
            entry["step"] = i
            gpu_cli.put_inst(alias, dict(entry))


class RegistryTest(unittest.TestCase):
    def test_concurrent_launches_keep_both_entries(self):
        with tempfile.TemporaryDirectory() as d:
            ps = [mp.Process(target=_launch_like, args=(d, "a%d" % k, k)) for k in range(4)]
            for p in ps:
                p.start()
            for p in ps:
                p.join()
            reg = gpu_cli.json.loads((Path(d) / "instances.json").read_text())
            self.assertEqual(sorted(reg), ["a0", "a1", "a2", "a3"])
            self.assertTrue(all(v["step"] == 29 for v in reg.values()))

    def test_put_none_removes(self):
        with tempfile.TemporaryDirectory() as d:
            _launch_like(d, "x", 1)
            with mock.patch.object(gpu_cli, "STATE", Path(d)), \
                 mock.patch.object(gpu_cli, "REGISTRY", Path(d) / "instances.json"), \
                 mock.patch.object(gpu_cli, "write_ssh_config", lambda reg: None):
                self.assertEqual(gpu_cli.put_inst("x", None), {})


if __name__ == "__main__":
    unittest.main()
