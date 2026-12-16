"""Viewer-driven residency and Windows shared-memory activity tests."""
import mmap
import os
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pc_connect
import runtime_residency as rr


class Monitoring(unittest.TestCase):
    def test_no_background_probe(self):
        class App:
            pass
        app = App()
        with patch.object(rr, 'descriptors', return_value=[]) as describe:
            rr.start(app)
            try:
                rr.invalidate(app)
                describe.assert_not_called()
                self.assertTrue(rr._services[app].dirty)
            finally:
                rr.stop(app)

    def test_remote_stream_cleanup(self):
        import threading
        head = SimpleNamespace(guard=threading.RLock())
        app = SimpleNamespace(preset_head=head)
        with self.assertRaises(ConnectionError):
            with pc_connect._active_sampler_request(head):
                with pc_connect._active_sampler_request(head):
                    self.assertEqual(head.active_requests, 2)
                self.assertTrue(rr._is_generating(app))
                raise ConnectionError()
        self.assertFalse(rr._is_generating(app))

    def test_busy_cold_cache(self):
        proc = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
        app = SimpleNamespace(stages=SimpleNamespace(procs=[(proc, None)]))
        self.assertTrue(rr._is_generating(app))
        self.assertTrue(rr._is_generating(SimpleNamespace(
            preset_head=SimpleNamespace(backend=SimpleNamespace(busy=True)))))
        probe = Mock(side_effect=AssertionError('unexpected OS probe'))
        rows = [dict(pid=proc.pid, process=proc, components=[], role='stages', log=None)]
        data = rr.sample(rows, inspect=probe, gpu_reader=probe, os_cache={}, full_os=False)
        self.assertEqual(data['processes'][0]['pid'], proc.pid)
        probe.assert_not_called()
        with patch.object(rr, 'descriptors', return_value=rows), patch.object(rr, 'sample', return_value=data) as sample:
            sampler = rr.Sampler()
            self.assertEqual(sampler.snapshot(app, force=True), data)
            self.assertFalse(sample.call_args.kwargs['full_os'])

    @unittest.skipUnless(os.name == 'nt', 'Windows mapping')
    def test_activity_lease(self):
        pid = os.getpid()
        app = pc_connect.Controller.__new__(pc_connect.Controller)
        row = dict(id='lease_test', start=3, end=4)
        with mmap.mmap(-1, 44, tagname=fr'Local\illama_stage_activity_{pid}_lease_test') as buf:
            struct.pack_into('<4s7I', buf, 0, b'ILAS', 1, pid, 3, 1, 2, 2, 0)
            struct.pack_into('<2B2x2I', buf, 32, 0, 1, 8, 12)
            self.assertIsNone(app._read_stage_activity(pid, dict(row, end=5)))
            self.assertEqual(buf[28:32], bytes(4))
            self.assertEqual(app._read_stage_activity(pid, row)[0]['freq'], [8, 12])
            self.assertNotEqual(buf[28:32], bytes(4))
        with mmap.mmap(-1, 44, tagname=fr'Local\illama_activity_{pid}') as buf:
            struct.pack_into('<4s4I', buf, 0, b'ILAC', 1, pid, 1, 2)
            struct.pack_into('<2B2x2I', buf, 32, 0, 1, 3, 9)
            self.assertEqual(app._read_native_activity(pid)['layers'][0]['freq'], [3, 9])
            self.assertNotEqual(buf[28:32], bytes(4))
