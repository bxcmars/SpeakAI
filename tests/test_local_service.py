from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import local_service as service


class LocalServiceTests(unittest.TestCase):
    def test_duplicate_start_and_unrelated_listener(self):
        with TemporaryDirectory() as folder, patch.object(service, "controller") as lock, \
                patch.object(service, "available", return_value=False), \
                patch.object(service, "identity") as identity, patch.object(service.subprocess, "Popen") as spawn:
            data = Path(folder)
            runtime = data / "runtime"
            runtime.mkdir()
            token = "a" * 32
            (runtime / "instance.txt").write_text(token)
            identity.return_value = token
            service.manage("start", data)
            identity.return_value = "other"
            for action in ("start", "restart", "stop"):
                with self.assertRaises(SystemExit):
                    service.manage(action, data)
            spawn.assert_not_called()
            self.assertFalse(list(runtime.glob("*.stop")))
            self.assertTrue(lock.called)

    def test_fixed_loopback(self):
        self.assertEqual(service.URL, "http://127.0.0.1:8765")
