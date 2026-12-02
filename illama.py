"""One application host for illama chat, model control, and compatible APIs."""
from pathlib import Path
import argparse,json,os,sys,threading,webbrowser
ROOT=Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / 'app'))

def main():
    p=argparse.ArgumentParser(description='illama')
    p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,default=8000)
    p.add_argument('--manager-port',type=int,default=19440);p.add_argument('--api-port',type=int,default=19443)
    p.add_argument('--no-browser',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--remote-control',action='store_true')
    p.add_argument('--console',action='store_true',help='own window: title, close = stop, pause on a startup error')
    p.add_argument('--data-dir',type=Path,default=ROOT/'connection-data')
    a=p.parse_args()
    if len({a.port,a.manager_port,a.api_port})!=3:raise ValueError('Ports must be distinct')
    if a.check:
        for rel in ['app/chat/illama_chat.py','app/chat/math_tools.py','dev/tools/illama/cluster/pc_connect.py']:
            if not (ROOT/rel).is_file():raise FileNotFoundError(ROOT/rel)
        print('illama unified application paths OK');return
    import illama_pending
    illama_pending.apply(ROOT)
    if os.name=='nt':
        import server_console
        server_console.show_own()
    os.environ.setdefault('ILLAMA_CHAT_DATA',str(ROOT.parent/'LLM/ollama_mobile_data'))
    sys.path[:0]=[str(ROOT/'app/chat'),str(ROOT/'dev/tools/illama/cluster')]
    import pc_connect
    import illama_chat as chat
    from http.server import ThreadingHTTPServer
    from unified_ui import make_handler
    app=pc_connect.Controller(a.data_dir,ROOT/'dev/tools/illama/cluster/profiles')
    chat.UNIFIED_CONTROLLER=app
    if a.console or os.name=='nt':own_console(app)
    servers=[];threads=[];stop=threading.Event()
    try:
        # Bind all ports before starting any service: a conflict must not leave a partial host.
        servers.append(pc_connect.make_server(app,'127.0.0.1',a.manager_port))
        servers.append(pc_connect.make_server(app,'127.0.0.1',a.api_port,api_only=True))
        chat.LOCAL_API_BASE=f'http://127.0.0.1:{servers[-1].server_port}'
        chat.ensure_store()
        servers.append(ThreadingHTTPServer((a.host,a.port),make_handler(chat,app,a.manager_port)))
        if a.remote_control:app.saved['remote_control']=True;app.persist()
        def control():
            while not stop.is_set():
                maintain_connections(app,pc_connect.Problem)
                stop.wait(3)
        threading.Thread(target=control,daemon=True).start()
        for server in servers:
            server.daemon_threads=True
            t=threading.Thread(target=server.serve_forever,daemon=True);t.start();threads.append(t)
        url=f'http://127.0.0.1:{a.port}/'
        print('illama: '+url,flush=True)
        print('Chat data: '+str(chat.DATA_DIR),flush=True)
        if a.console:print('이 창을 닫거나 Ctrl+C를 누르면 illama 서버와 실행 중인 모델이 종료됩니다. 다시 시작하려면 "illama 실행.cmd"를 실행하십시오.',flush=True)
        if not a.no_browser:webbrowser.open(url)
        while not stop.wait(1):
            if not all(t.is_alive() for t in threads):raise RuntimeError('Application listener stopped')
    except KeyboardInterrupt:pass
    finally:
        stop.set()
        try:app.close()
        except Exception:pass
        for server,t in zip(servers,threads):
            try:server.shutdown()
            except Exception:pass
        for server in servers:
            try:server.server_close()
            except Exception:pass
def maintain_connections(app, problem_type):
    """One host owns both the local API and bidirectional peer listener automatically while the server is running."""
    try:
        if not app.worker_server:
            app.start_worker()
    except (problem_type,OSError) as exc:
        app.control_error=str(exc)


def own_console(app):
    """Windows: title the window, and stop the engines this app started when the window is closed (they run without
    a console of their own, so closing this one would otherwise leave them holding the GPU and the ports)."""
    if os.name!='nt':return
    import ctypes
    k32=ctypes.windll.kernel32
    import server_console
    server_console.show_own()
    k32.SetConsoleTitleW('illama 서버')
    def on_event(kind):
        if kind in (2,5,6):   # window closed, log off, shut down: a few seconds remain
            try:app.close()
            except Exception:pass
        return False          # then the default handling ends the process (Ctrl+C still raises KeyboardInterrupt)
    own_console.handler=ctypes.WINFUNCTYPE(ctypes.c_int,ctypes.c_uint)(on_event)   # kept alive for the process
    k32.SetConsoleCtrlHandler(own_console.handler,True)

if __name__=='__main__':
    try:main()
    except Exception:
        if '--console' not in sys.argv:raise
        import traceback;traceback.print_exc()
        input('illama 서버가 시작되지 않았습니다. 위 오류를 확인한 뒤 Enter를 누르면 창이 닫힙니다.')
        sys.exit(1)
