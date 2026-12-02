"""The preset reply must survive model loading beyond the normal proxy timeout."""
import io
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unified_ui import make_handler


class ManagerProxy(unittest.TestCase):
    def dispatch(self, target, upstream_error=False):
        chat = SimpleNamespace(Handler=BaseHTTPRequestHandler)
        handler_type = make_handler(chat, None, 19440)
        handler = object.__new__(handler_type)
        handler.path = '/manager' + target
        handler.command = 'POST'
        handler.server = SimpleNamespace(server_port=8000)
        handler.connection = Mock()
        handler.connection.getsockname.return_value = ('127.0.0.1', 8000)
        handler.headers = {'Host': '127.0.0.1:8000'}
        handler.rfile, handler.wfile = io.BytesIO(), io.BytesIO()
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        payload = b'{"result":"test"}'
        stream = io.BytesIO(payload)
        stream.status, stream.headers = 200, {'Content-Type': 'application/json'}
        with patch('unified_ui.urllib.request.build_opener') as build:
            send = build.return_value.open
            if upstream_error:
                send.side_effect = urllib.error.HTTPError('', 409, 'conflict', stream.headers, stream)
            else:
                send.return_value = stream
            self.assertTrue(handler.integrated())
        handler.send_response.assert_called_once_with(409 if upstream_error else 200)
        self.assertEqual(handler.wfile.getvalue(), payload)
        return send.call_args.kwargs['timeout']

    def test_preset_waits_for_manager_success_or_failure(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                self.assertIsNone(self.dispatch('/api/presets/apply', failed))

    def test_ordinary_manager_request_keeps_timeout(self):
        self.assertEqual(self.dispatch('/api/state'), 60)


if __name__ == '__main__':
    unittest.main()
