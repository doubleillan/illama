"""Same-origin administration over the integrated chat listener, including LAN/Tailscale."""
import json,urllib.request,urllib.error,urllib.parse

def make_handler(chat,app,manager_port):
    class Handler(chat.Handler):
        def integrated(self):
            path=urllib.parse.urlsplit(self.path).path
            if path=='/illama/health':
                return chat.json_response(self,{'service':'illama-unified','chat':True,'manager':True}) or True
            if not path.startswith('/manager/'):return False
            # Use the address actually reached by this connection, as chat settings do.
            # Keep the internal manager loopback-only and retain its CSRF token check.
            host=self.headers.get('Host','');origin=self.headers.get('Origin')
            address=self.connection.getsockname()[0]
            authority=f'[{address}]' if ':' in address else address
            expected={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}',f'{authority}:{self.server.server_port}'}
            if host not in expected or (origin and origin!='http://'+host):
                self.send_error(403,'PC administration requires the same origin');return True
            target=self.path[len('/manager'):]
            allowed=target in ('/','/app.js','/style.css') or target.startswith('/api/')
            if not allowed:self.send_error(404);return True
            size=int(self.headers.get('Content-Length','0'))
            if size<0 or size>16*1024*1024 or self.headers.get('Transfer-Encoding'):
                self.send_error(413);return True
            body=self.rfile.read(size) if self.command=='POST' else None
            headers={'Content-Type':'application/json','X-Illama-Token':self.headers.get('X-Illama-Token','')}
            req=urllib.request.Request(f'http://127.0.0.1:{manager_port}'+target,data=body,headers=headers,method=self.command)
            try:
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                # Applying a preset waits for the manager's load or failure
                # response. Loading large local/remote models can take minutes.
                applying_preset = self.command == 'POST' and target == '/api/presets/apply'
                try:response=opener.open(req,timeout=None if applying_preset else 60)
                except urllib.error.HTTPError as e:response=e
                with response:
                    data=response.read();status=response.status;mime=response.headers.get('Content-Type','application/octet-stream')
                if target=='/':data=data.replace(b'data-manager-base=""',b'data-manager-base="/manager"',1)
                self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
            except (OSError,ValueError) as exc:chat.json_response(self,{'error':str(exc)},502)
            return True
        def do_GET(self):
            if not self.integrated():super().do_GET()
        def do_POST(self):
            if not self.integrated():super().do_POST()
    return Handler
