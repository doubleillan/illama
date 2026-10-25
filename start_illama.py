from pathlib import Path
import argparse,json,subprocess,sys,time,urllib.request,webbrowser
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def running():
        try:
            with opener.open('http://127.0.0.1:8000/illama/health',timeout=2) as r:return json.load(r).get('service')=='illama-unified'
        except Exception:return False
    if not running():
        # The server runs in a window of its own (closing it stops the server); its messages and errors show there.
        proc=subprocess.Popen([sys.executable,'-B',str(ROOT/'illama.py'),'--no-browser','--console'],cwd=ROOT,
                              creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
        for _ in range(120):
            if running():break
            if proc.poll() is not None:raise SystemExit('illama could not start. See the "illama 서버" window for the error.')
            time.sleep(.5)
        else:raise SystemExit('illama startup could not be verified')
    if not a.no_browser:webbrowser.open('http://127.0.0.1:8000/')
    print('illama: http://127.0.0.1:8000/')
if __name__=='__main__':main()
