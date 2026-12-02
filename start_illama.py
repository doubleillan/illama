from pathlib import Path
import argparse,json,os,subprocess,sys,tempfile,time,urllib.request,webbrowser
ROOT=Path(__file__).resolve().parent

def server_command():
    if sys.platform=='win32':
        cmd=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/cmd.exe'
        return [str(cmd),'/d','/k','call',str(ROOT/'illama 서버.cmd')]
    return [sys.executable,'-B',str(ROOT/'illama.py'),'--no-browser','--console']
def main():
    p=argparse.ArgumentParser();p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def running():
        try:
            with opener.open('http://127.0.0.1:8000/illama/health',timeout=2) as r:return json.load(r).get('service')=='illama-unified'
        except Exception:return False
    if not running():
        # CMD owns the visible server window; Python runs inside that same
        # console. /k leaves the CMD prompt available after the server exits.
        env=os.environ.copy();exit_file=None
        if sys.platform=='win32':
            data=ROOT/'connection-data';data.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(dir=data,prefix='cmd-server-',suffix='.exit');os.close(fd)
            exit_file=Path(name);env['ILLAMA_SERVER_EXIT_FILE']=str(exit_file)
        proc=subprocess.Popen(server_command(),cwd=ROOT,env=env,
                              creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
        for _ in range(120):
            if running():break
            if exit_file is not None and exit_file.read_text(encoding='ascii').strip():
                raise SystemExit('illama could not start. See the "illama 서버" CMD window for the error.')
            if proc.poll() is not None:raise SystemExit('illama could not start. See the "illama 서버" window for the error.')
            time.sleep(.5)
        else:raise SystemExit('illama startup could not be verified')
    if sys.platform=='win32':
        sys.path.insert(0,str(ROOT/'app'))
        import server_console
        server_console.show_existing()
    if not a.no_browser:webbrowser.open('http://127.0.0.1:8000/')
    print('illama: http://127.0.0.1:8000/')
if __name__=='__main__':main()
