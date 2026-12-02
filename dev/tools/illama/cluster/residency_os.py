"""Read-only process memory; physical file residency is not file size or commit."""
import ctypes as C
from array import array
import os
from pathlib import Path
import re
import time
from functools import lru_cache


@lru_cache(maxsize=256)
def native_path(path):
    """Metadata-only NT path fallback when QueryDosDevice is restricted."""
    if os.name!='nt':return None
    k=C.WinDLL('kernel32',use_last_error=True)
    k.CreateFileW.argtypes=[C.c_wchar_p,C.c_ulong,C.c_ulong,C.c_void_p,C.c_ulong,C.c_ulong,C.c_void_p]
    k.CreateFileW.restype=C.c_void_p
    k.GetFinalPathNameByHandleW.argtypes=[C.c_void_p,C.c_wchar_p,C.c_ulong,C.c_ulong]
    k.CloseHandle.argtypes=[C.c_void_p]
    handle=k.CreateFileW(str(path),0x80,7,None,3,0x02000000,None)
    if handle in (None,C.c_void_p(-1).value):return None
    try:
        text=C.create_unicode_buffer(32768)
        n=k.GetFinalPathNameByHandleW(handle,text,len(text),2)
        return text.value if 0<n<len(text) else None
    finally:k.CloseHandle(handle)


def linux_process(pid):
    base=Path('/proc')/str(pid)
    status={k:v.strip() for line in (base/'status').read_text().splitlines() if ':' in line for k,v in [line.split(':',1)]}
    files={};name=None
    for line in (base/'smaps').read_text().splitlines():
        if re.match(r'^[0-9a-f]+-',line):
            fields=line.split(None,5);name=fields[5] if len(fields)>5 and fields[5].startswith('/') else None
        elif name and line.startswith('Rss:'):files[name]=files.get(name,0)+int(line.split()[1])*1024
    return {'ram_bytes':int(status['VmRSS'].split()[0])*1024,'private_commit_bytes':None,
            'mapped_files':files,'gpu_bytes':None,'ram_source':'proc-smaps'}


class Region(C.Structure):
    _fields_=[('base',C.c_void_p),('allocation',C.c_void_p),('protection',C.c_ulong),
              ('partition',C.c_ushort),('size',C.c_size_t),('state',C.c_ulong),('protect',C.c_ulong),('kind',C.c_ulong)]
class Page(C.Structure):
    _fields_=[('address',C.c_void_p),('flags',C.c_size_t)]
class Counters(C.Structure):
    _fields_=[('size',C.c_ulong),('faults',C.c_ulong)]+[(x,C.c_size_t) for x in
        ('peak_ws','ws','peak_paged_pool','paged_pool','peak_nonpaged_pool','nonpaged_pool','pagefile','peak_pagefile','private')]


def windows_process(pid,include_maps=True):
    k=C.WinDLL('kernel32',use_last_error=True);p=C.WinDLL('psapi',use_last_error=True)
    k.OpenProcess.argtypes=[C.c_ulong,C.c_int,C.c_ulong];k.OpenProcess.restype=C.c_void_p
    k.CloseHandle.argtypes=[C.c_void_p]
    k.VirtualQueryEx.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(Region),C.c_size_t];k.VirtualQueryEx.restype=C.c_size_t
    k.QueryDosDeviceW.argtypes=[C.c_wchar_p,C.c_wchar_p,C.c_ulong]
    p.GetProcessMemoryInfo.argtypes=[C.c_void_p,C.POINTER(Counters),C.c_ulong]
    p.GetMappedFileNameW.argtypes=[C.c_void_p,C.c_void_p,C.c_wchar_p,C.c_ulong]
    p.QueryWorkingSetEx.argtypes=[C.c_void_p,C.c_void_p,C.c_ulong]
    handle=k.OpenProcess(0x410,False,pid)
    if not handle:raise C.WinError(C.get_last_error())
    drives={}
    for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        text=C.create_unicode_buffer(32768)
        if k.QueryDosDeviceW(letter+':',text,len(text)):drives[text.value.casefold()]=letter+':'
    def path(value):
        for device,drive in drives.items():
            if value.casefold().startswith(device+'\\'):return drive+value[len(device):]
        return value
    try:
        c=Counters();c.size=C.sizeof(c)
        if not p.GetProcessMemoryInfo(handle,C.byref(c),c.size):raise C.WinError(C.get_last_error())
        out={'ram_bytes':c.ws,'private_commit_bytes':c.private,'mapped_files':{},'gpu_bytes':None,'ram_source':'windows-working-set'}
        if not include_maps:return out
        region=Region();address=0
        while k.VirtualQueryEx(handle,address,C.byref(region),C.sizeof(region)):
            begin=region.base or 0;end=begin+region.size
            if end<=address:break
            if region.state==0x1000 and region.kind==0x40000:
                text=C.create_unicode_buffer(32768)
                if p.GetMappedFileNameW(handle,begin,text,len(text)) and text.value.lower().endswith(('.gguf','.safetensors','.bin')):
                    resident=0
                    for lo in range(begin,end,4096*16384):
                        count=(min(end,lo+4096*16384)-lo+4095)//4096
                        pages=(Page*count)()
                        for i in range(count):pages[i].address=lo+i*4096
                        if not p.QueryWorkingSetEx(handle,pages,C.sizeof(pages)):raise C.WinError(C.get_last_error())
                        resident+=sum(4096 for entry in pages if entry.flags&1)
                    name=path(text.value);out['mapped_files'][name]=out['mapped_files'].get(name,0)+resident
            address=end
        return out
    finally:k.CloseHandle(handle)


_pdh_lock=None
_pdh_state=None

def gpu_process_memory():
    """Windows PDH dedicated & shared GPU memory per process across adapters."""
    if os.name!='nt':return {},{}
    global _pdh_lock,_pdh_state
    import threading
    if _pdh_lock is None:_pdh_lock=threading.Lock()
    class Value(C.Structure):_fields_=[('status',C.c_ulong),('bytes',C.c_longlong)]
    class Item(C.Structure):_fields_=[('name',C.c_wchar_p),('value',Value)]
    with _pdh_lock:
        if _pdh_state is None:
            d=C.WinDLL('pdh');query=C.c_void_p();c_ded=C.c_void_p();c_shr=C.c_void_p()
            d.PdhOpenQueryW.argtypes=[C.c_wchar_p,C.c_size_t,C.POINTER(C.c_void_p)]
            d.PdhAddEnglishCounterW.argtypes=[C.c_void_p,C.c_wchar_p,C.c_size_t,C.POINTER(C.c_void_p)]
            d.PdhCollectQueryData.argtypes=[C.c_void_p]
            d.PdhGetFormattedCounterArrayW.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.POINTER(C.c_ulong),C.c_void_p]
            d.PdhCloseQuery.argtypes=[C.c_void_p]
            if d.PdhOpenQueryW(None,0,C.byref(query)):return {},{}
            has_ded=d.PdhAddEnglishCounterW(query,r'\GPU Process Memory(*)\Dedicated Usage',0,C.byref(c_ded))==0
            has_shr=d.PdhAddEnglishCounterW(query,r'\GPU Process Memory(*)\Shared Usage',0,C.byref(c_shr))==0
            if not (has_ded or has_shr):
                d.PdhCloseQuery(query);return {},{}
            if d.PdhCollectQueryData(query):
                d.PdhCloseQuery(query);return {},{}
            time.sleep(.05)
            _pdh_state=(d,query,c_ded if has_ded else None,c_shr if has_shr else None)
        d,query,c_ded,c_shr=_pdh_state
        def read_counter(handle):
            if not handle:return {}
            size=C.c_ulong();count=C.c_ulong()
            d.PdhGetFormattedCounterArrayW(handle,0x400,C.byref(size),C.byref(count),None)
            if not size.value:return {}
            buf=C.create_string_buffer(size.value)
            if d.PdhGetFormattedCounterArrayW(handle,0x400,C.byref(size),C.byref(count),buf):return {}
            items=C.cast(buf,C.POINTER(Item));out={}
            for i in range(count.value):
                item=items[i];match=re.match(r'pid_(\d+)_',item.name or '')
                if match and item.value.status in (0,1):
                    pid=int(match[1]);out[pid]=out.get(pid,0)+max(0,item.value.bytes)
            return out
        if d.PdhCollectQueryData(query):
            d.PdhCloseQuery(query);_pdh_state=None;return {},{}
        return (read_counter(c_ded),read_counter(c_shr))


def gpu_processes():
    """Windows PDH allocated dedicated memory, per process across adapters; no subtraction."""
    return gpu_process_memory()[0]


def process_memory(pid,include_maps=True):return windows_process(pid,include_maps) if os.name=='nt' else linux_process(pid)


def process_create_time(pid):
    """Process start time as POSIX epoch seconds without requiring psutil."""
    if os.name!='nt':
        try:return (Path('/proc')/str(pid)).stat().st_mtime
        except OSError:return None
    class FileTime(C.Structure):_fields_=[('lo',C.c_ulong),('hi',C.c_ulong)]
    k=C.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[C.c_ulong,C.c_int,C.c_ulong];k.OpenProcess.restype=C.c_void_p
    k.GetProcessTimes.argtypes=[C.c_void_p,C.POINTER(FileTime),C.POINTER(FileTime),C.POINTER(FileTime),C.POINTER(FileTime)]
    k.CloseHandle.argtypes=[C.c_void_p]
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:return None
    try:
        ct,et,kt,ut=FileTime(),FileTime(),FileTime(),FileTime()
        if not k.GetProcessTimes(handle,C.byref(ct),C.byref(et),C.byref(kt),C.byref(ut)):return None
        ticks=(ct.hi<<32)|ct.lo
        return ticks/10_000_000.0-11644473600.0
    finally:k.CloseHandle(handle)


def tensor_residency(pid,ranges,timeout=6):
    """Query valid host pages without reading/faulting them. Incomplete ranges stay unknown."""
    if os.name!='nt' or timeout<=0:return {}
    k=C.WinDLL('kernel32',use_last_error=True);p=C.WinDLL('psapi',use_last_error=True)
    k.OpenProcess.argtypes=[C.c_ulong,C.c_int,C.c_ulong];k.OpenProcess.restype=C.c_void_p
    k.CloseHandle.argtypes=[C.c_void_p]
    p.QueryWorkingSetEx.argtypes=[C.c_void_p,C.c_void_p,C.c_ulong]
    p.GetMappedFileNameW.argtypes=[C.c_void_p,C.c_void_p,C.c_wchar_p,C.c_ulong]
    handle=k.OpenProcess(0x410,False,pid)
    if not handle:raise C.WinError(C.get_last_error())
    result={};deadline=time.monotonic()+timeout
    chunk_bytes=4096*65536
    try:
        for ident,address,size in ranges:
            if not 0<address<2**63 or not 0<size<2**40:continue
            lo=address//4096*4096;end=address+size;resident=0;complete=True
            for begin in range(lo,end,chunk_bytes):
                if time.monotonic()>deadline:complete=False;break
                count=(min(end,begin+chunk_bytes)-begin+4095)//4096
                words=array('Q',[0])*(count*2)
                words[::2]=array('Q',range(begin,begin+count*4096,4096))
                raw=(C.c_char*(len(words)*words.itemsize)).from_buffer(words)
                if not p.QueryWorkingSetEx(handle,raw,C.sizeof(raw)):complete=False;break
                resident+=sum(4096 for bits in words[1::2] if bits&1)
                if words[1]&1:resident-=max(0,address-begin)
                last=begin+(count-1)*4096
                if words[-1]&1:resident-=max(0,last+4096-end)
            if complete:
                name=C.create_unicode_buffer(32768)
                mapped=bool(p.GetMappedFileNameW(handle,address,name,len(name)))
                result[ident]={'resident_bytes':resident,'file_backed':mapped}
            if time.monotonic()>deadline:break
        return result
    finally:k.CloseHandle(handle)
