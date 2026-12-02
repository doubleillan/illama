"""Visible Windows console for the main server; never starts a second server."""
import os,sys

TITLE='illama 서버'

class ConsoleTee:
    def __init__(self,original,console):self.original,self.console=original,console
    def write(self,text):
        count=self.original.write(text)
        try:self.console.write(text);self.console.flush()
        except (OSError,ValueError):pass
        return count
    def flush(self):
        self.original.flush()
        try:self.console.flush()
        except (OSError,ValueError):pass
    def __getattr__(self,name):return getattr(self.original,name)

def api():
    import ctypes as C
    k=C.WinDLL('kernel32',use_last_error=True);u=C.WinDLL('user32',use_last_error=True)
    k.GetConsoleWindow.restype=C.c_void_p
    k.GetConsoleProcessList.argtypes=[C.POINTER(C.c_ulong),C.c_ulong]
    k.AttachConsole.argtypes=[C.c_ulong]
    k.SetConsoleTitleW.argtypes=[C.c_wchar_p]
    u.ShowWindow.argtypes=[C.c_void_p,C.c_int]
    u.IsWindowVisible.argtypes=[C.c_void_p]
    u.FindWindowW.argtypes=[C.c_wchar_p,C.c_wchar_p];u.FindWindowW.restype=C.c_void_p
    return C,k,u

def show_own(create=True):
    if os.name!='nt':return False
    _,k,u=api();window=k.GetConsoleWindow()
    if not window and create:
        if not k.AllocConsole():return False
        window=k.GetConsoleWindow()
    if not window:return False
    k.SetConsoleTitleW(TITLE);u.ShowWindow(window,9)
    # Explicit redirection can coexist with a console (earlier launchers did
    # this). Keep its original log stream, and display the same output too.
    for name in ('stdout','stderr'):
        original=getattr(sys,name)
        if original is None:
            try:setattr(sys,name,open('CONOUT$','w',encoding='utf8',buffering=1))
            except OSError:pass
        elif not isinstance(original,ConsoleTee) and not original.isatty():
            try:setattr(sys,name,ConsoleTee(original,open('CONOUT$','w',encoding='utf8',buffering=1)))
            except OSError:pass
    if sys.stdin is None:
        try:sys.stdin=open('CONIN$','r',encoding='utf8')
        except OSError:pass
    return bool(u.IsWindowVisible(window))

def show_existing():
    if os.name!='nt':return False
    _,_,u=api();window=u.FindWindowW('ConsoleWindowClass',TITLE)
    if not window:return False
    u.ShowWindow(window,9)
    return bool(u.IsWindowVisible(window))

def restore_process(pid):
    """Attach to the verified server PID's existing console; no signals/termination."""
    if os.name!='nt':return {'visible':False,'reason':'not Windows'}
    C,k,u=api()
    k.FreeConsole()  # detach this short-lived helper only
    if not k.AttachConsole(pid):return {'visible':False,'reason':'target has no attachable console','winerror':C.get_last_error()}
    try:
        pids=(C.c_ulong*1024)();n=k.GetConsoleProcessList(pids,len(pids))
        if pid not in list(pids)[:min(n,len(pids))]:return {'visible':False,'reason':'console owner mismatch'}
        window=k.GetConsoleWindow()
        if not window:return {'visible':False,'reason':'no console window'}
        before=bool(u.IsWindowVisible(window));u.ShowWindow(window,9)
        return {'pid':pid,'window':window,'was_visible':before,'visible':bool(u.IsWindowVisible(window)),'restarted':False}
    finally:k.FreeConsole()
