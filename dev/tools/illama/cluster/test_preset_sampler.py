import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app_api import _AdapterRWLock
from pc_connect import make_server
import preset_sampler


class PresetSamplerTakeover(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.local = SimpleNamespace(
            server=Path("illama.exe"),
            chain=None,
            status=lambda: {"model": "resident-standalone"},
            stop=Mock(side_effect=lambda: self.events.append("unload")),
        )
        self.app = SimpleNamespace(
            api=SimpleNamespace(lock=_AdapterRWLock()),
            data=Path("."),
            llama=self.local,
            saved={"worker": {"allow": "127.0.0.1"}},
            stages=SimpleNamespace(active=lambda: False),
        )
        worker = self.app.preset_head = preset_sampler.Worker(self.app)
        self.app.active = lambda: self.app.stages.active() or worker.alive()
        self.model = {"id": "distributed-output"}
        self.enterContext(patch.object(worker, "preflight", return_value=self.model))
        self.enterContext(patch.object(preset_sampler, "EmbeddedHead",
                                      return_value=SimpleNamespace(rows=[{"model": self.model["id"]}])))
        backend = Mock()
        backend.ensure.side_effect = lambda *a, **k: self.events.append("load")
        self.make_backend = self.enterContext(patch.object(preset_sampler.engines, "LlamaBackend", return_value=backend))
        server = self.app.worker_server = make_server(self.app, "127.0.0.1", 0, worker=True)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/worker/preset-head/start"

    def start_head(self, context=4096):
        request = Request(self.url, json.dumps({"session": "a" * 32, "settings": {"context": context}}).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=4) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_idle_standalone_unloads_before_remote_sampler_load(self):
        code, result = self.start_head()
        self.assertEqual(code, 200, result)
        self.assertEqual(result["model"], self.model["id"])
        self.assertEqual(self.events, ["unload", "load"])

    def test_active_local_generation_is_not_unloaded(self):
        self.assertTrue(self.app.api.lock.acquire_shared(blocking=False))
        self.addCleanup(self.app.api.lock.release_shared)
        code, result = self.start_head()
        self.assertEqual(code, 409, result)
        self.local.stop.assert_not_called()

    def test_existing_distributed_session_is_not_unloaded(self):
        self.local.chain = object()
        code, result = self.start_head()
        self.assertEqual(code, 400, result)
        self.local.stop.assert_not_called()

    def test_invalid_preset_does_not_unload_standalone(self):
        code, result = self.start_head(context=0)
        self.assertEqual(code, 400, result)
        self.local.stop.assert_not_called()

    def test_unconfirmed_unload_prevents_sampler_start(self):
        self.local.stop.side_effect = None
        self.local.stop.return_value = "cleanup pending"
        code, result = self.start_head()
        self.assertEqual((code, result["error"]), (400, "cleanup pending"))
        self.make_backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
