"""Reserve physical RAM by bounding only the engines owned by this host.

Windows working-set limits govern physical residency. They do not cap virtual
allocations or use the pagefile/commit limit as a proxy for available RAM.
"""
import ctypes
import json
import math
import os
import threading
import time
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20


def reserve_bytes(options):
    if 'ram-margin' in options and type(options['ram-margin']) is not bool:
        raise ValueError('RAM 여유 사용은 켜기·끄기 값이어야 합니다.')
    if options.get('ram-margin', True) is False:
        return 0
    value = options.get('ram-margin-gib', 2)
    if type(value) not in (int, float) or not math.isfinite(value) or not .1 <= value <= 256:
        raise ValueError('RAM 여유 범위는 0.1~256 GiB입니다.')
    return int(value * GIB)


def process_options(options, rows):
    policies = [{**options, **r.get('execution_settings', {})} for r in rows] or [options]
    reserve = max(reserve_bytes(p) for p in policies)
    return {'ram-margin': bool(reserve), 'ram-margin-gib': reserve / GIB if reserve else 2}


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ('total', 'available', 'pagefile', 'pagefile_available', 'virtual', 'virtual_available', 'extended')]


class ProcessCounters(ctypes.Structure):
    _fields_ = [('size', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in
        ('peak_ws', 'ws', 'peak_paged_pool', 'paged_pool', 'peak_nonpaged_pool', 'nonpaged_pool', 'pagefile', 'peak_pagefile', 'private')]


class Windows:
    def __init__(self):
        self.k = ctypes.WinDLL('kernel32', use_last_error=True)
        self.p = ctypes.WinDLL('psapi', use_last_error=True)
        self.k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        self.k.OpenProcess.restype = ctypes.c_void_p
        self.k.CloseHandle.argtypes = [ctypes.c_void_p]
        self.k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.k.GetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_ulong)]
        self.k.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
        self.k.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        self.p.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessCounters), ctypes.c_ulong]

    def available(self):
        s = MemoryStatus()
        s.length = ctypes.sizeof(s)
        if not self.k.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise ctypes.WinError(ctypes.get_last_error())
        return s.available

    def open(self, pid):
        handle = self.k.OpenProcess(0x100000 | 0x400 | 0x100, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def alive(self, handle):
        return self.k.WaitForSingleObject(handle, 0) == 258

    def working_set(self, handle):
        c = ProcessCounters()
        c.size = ctypes.sizeof(c)
        if not self.p.GetProcessMemoryInfo(handle, ctypes.byref(c), c.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return c.ws

    def limits(self, handle):
        lo, hi, flags = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_ulong()
        if not self.k.GetProcessWorkingSetSizeEx(handle, ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(flags)):
            raise ctypes.WinError(ctypes.get_last_error())
        return lo.value, hi.value, flags.value

    def set_limits(self, handle, limits):
        if not self.k.SetProcessWorkingSetSizeEx(handle, *limits):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self, handle):
        self.k.CloseHandle(handle)


class Residency:
    def __init__(self, os_api, pid, reserve, log):
        self.api, self.pid, self.reserve, self.log = os_api, pid, reserve, Path(log)
        self.handle = os_api.open(pid)
        try:
            self.original = os_api.limits(self.handle)
        except BaseException:
            os_api.close(self.handle)
            raise
        self.applied = None
        self.last_log = 0
        self.last_error = None

    def close(self):
        if self.handle is None:
            return
        try:
            if self.api.alive(self.handle) and self.applied and self.api.limits(self.handle) == self.applied:
                self.api.set_limits(self.handle, self.original)
        finally:
            self.api.close(self.handle)
            self.handle = None

    def record(self, value):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open('a', encoding='utf8') as stream:
            stream.write(json.dumps({'time': time.time(), 'pid': self.pid, **value}) + '\n')

    def limit(self, available, working_set, share):
        # A zero reserve disables this policy and restores the original limits.
        if not self.reserve:
            if self.applied:
                self.api.set_limits(self.handle, self.original)
                self.applied = None
            return
        target = max(4 * MIB, working_set + int((available - self.reserve) * share))
        target = target // 4096 * 4096
        # Only update a meaningful change. Keep a small recovery hysteresis so
        # faulting a hot page does not repeatedly resize the OS working set.
        if self.applied and abs(target - self.applied[1]) < 16 * MIB:
            return
        if not self.applied and available >= self.reserve:
            return
        limits = (min(self.original[0], target), target, (self.original[2] | 0x4 | 0x2) & ~0x9)
        self.api.set_limits(self.handle, limits)
        self.applied = limits
        if available < self.reserve or time.monotonic() - self.last_log >= 5:
            self.record({'available_bytes': available, 'reserve_bytes': self.reserve,
                         'working_set_bytes': working_set, 'working_set_max_bytes': target})
            self.last_log = time.monotonic()


class Supervisor:
    def __init__(self, os_api=None):
        self.api = os_api or (Windows() if os.name == 'nt' else None)
        self.guard = threading.RLock()
        self.items = {}
        self.thread = None
        self.wake = threading.Event()

    def add(self, pid, options, log):
        reserve = reserve_bytes(options)
        if not reserve or self.api is None:
            return None
        with self.guard:
            if pid not in self.items:
                self.items[pid] = Residency(self.api, pid, reserve, log)
            else:
                self.items[pid].reserve = reserve
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self.run, daemon=True, name='illama-physical-ram-reserve')
                self.thread.start()
            self.wake.set()
        return pid

    def remove(self, pid):
        with self.guard:
            item = self.items.pop(pid, None)
            if item:
                item.close()
            self.wake.set()

    def tick(self):
        with self.guard:
            for pid, item in list(self.items.items()):
                if not self.api.alive(item.handle):
                    item.close()
                    del self.items[pid]
            if not self.items:
                return False
            available = self.api.available()
            active = list(self.items.values())
            amounts = {x.pid: self.api.working_set(x.handle) for x in active}
            total = max(1, sum(amounts.values()))
            # Multiple engine processes on one PC share the reserve. Reclaim a
            # single deficit across them, instead of reclaiming it once per PID.
            reserve = max(x.reserve for x in active)
            for x in active:
                try:
                    configured = x.reserve
                    x.reserve = reserve
                    x.limit(available, amounts[x.pid], amounts[x.pid] / total)
                    x.last_error = None
                except OSError as error:
                    if x.last_error != str(error):
                        x.record({'error': str(error), 'reserve_bytes': reserve, 'available_bytes': available})
                        x.last_error = str(error)
                finally:
                    x.reserve = configured
            return True

    def run(self):
        while True:
            try:
                if not self.tick():
                    # add() and this exit must share the lock, so add() cannot
                    # observe a live thread which is just about to disappear.
                    with self.guard:
                        if not self.items:
                            self.thread = None
                            return
            except OSError:
                pass
            self.wake.wait(.25)
            self.wake.clear()


supervisor = Supervisor()


def attach(process, options, data):
    return supervisor.add(process.pid, options, Path(data) / 'ram-reserve.jsonl')


def release(pid):
    if pid is not None:
        supervisor.remove(pid)
