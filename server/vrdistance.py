"""The VR draw distance (Windows): the game's OpenXR eye views reach a fixed 10000 m, past which the far field (a
mountain range 13 km away, Monte Fitz Roy from El Chalten) is not drawn in the headset while the desktop view shows it.
The cut-off is a plane across the view, so a range dead ahead vanishes and shows again at the edge of the eye.

No setting or Lua script changes it: this finds the value in the running game's code and points it at the distance
the settings page asks (vrDrawDistanceKm; 0 leaves the game's own 10 km, and puts it back after a patch). The world
server applies it (earthd: the mod's 'vr_draw' message, after every hello and on a change of the setting); nothing on
disk changes but a small state file (STATE_FILE: what was patched in which game process, so a later value or a
restarted server can change it again or undo it). Closing the game ends the patch.

    python server/vrdistance.py scan          find the places, change nothing
    python server/vrdistance.py set 40000     patch (or change) to 40000 m
    python server/vrdistance.py restore       put the game's 10000 m back
    python server/vrdistance.py selftest      the scanner on synthetic data

The search is a Python port of the VR draw distance part of BeamNG-VRS (src/vr_far_scan.hpp and src/vr_far_patch.cpp,
https://github.com/Letrange-g/BeamNG-VRS):
  1. find the anchor strings "oxrView", "OpenXrHelper", "recentering event honored";
  2. find the functions that reference them (via the x64 unwind table, .pdata);
  3. add the functions those call, two levels deep;
  4. in them, find 10000 as a float/double immediate operand, or a RIP-relative reference to a 10000 constant in the
     game's data.
Immediates are overwritten in place. Constant references are redirected to our own 16-byte slot (float at +0, double
at +8) allocated within reach of the image, so the game's shared 10000 constant, used by unrelated code, is never
modified. A RIP-relative reference is only accepted where the byte before the disp32 is a RIP-relative ModRM byte
(mod=00, rm=101), which every real x64 RIP-relative operand has (stricter than BeamNG-VRS: it only rejects byte
coincidences). Guards: nothing is patched without the anchors, above MAX_SITES sites (an unusual match after a game
update), or where the bytes changed between the scan and the write; the game is paused only for the writes.

Based on BeamNG-VRS, used under its MIT license:

    Copyright (c) 2026 BeamNG-VRS contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""
import argparse
import bisect
import json
import logging
import os
import re
import struct
import sys
import tempfile
import threading
import time

log = logging.getLogger("earthd.vrdistance")

GAME_EXES = ("BeamNG.drive.x64.exe", "BeamNG.drive.exe")
GAME_DEFAULT_M = 10000.0
MIN_DISTANCE, MAX_DISTANCE = 100, 1_000_000
MAX_SITES = 20          # above this nothing is patched: the scan may have matched unrelated code
FAR_FLOAT = struct.pack("<f", 10000.0)
FAR_DOUBLE = struct.pack("<d", 10000.0)
ANCHORS = (b"oxrView", b"OpenXrHelper", b"recentering event honored")
KINDS = ("float-imm", "double-imm", "float-const", "double-const")
# RIP-relative ModRM bytes: mod=00, rm=101, any reg (0x05, 0x0D, ..., 0x3D).
_RIP_MODRM = re.compile(b"[" + b"".join(b"\\x%02x" % m for m in range(256) if m & 0xC7 == 0x05) + b"]")
_BASE = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
STATE_FILE = os.path.join(_BASE, "beamng-earth", "vr_draw_distance.json")    # (apppaths.data_dir on Windows)
_lock = threading.Lock()


# --- the scanner (any bytes; selftest) ------------------------------------------------------------------------------
class Image:
    """A copy of the executable image: bytes indexed by RVA, plus readable section ranges."""

    def __init__(self, buf, code, data):
        self.buf = buf      # bytes/bytearray, length = SizeOfImage
        self.size = len(buf)
        self.code = code    # [(begin, end)] executable sections
        self.data = data    # [(begin, end)] readable, non-executable, non-discardable sections


def _inside(ranges, offset):
    return any(b <= offset < e for b, e in ranges)


def _find(buf, ranges, pattern, alignment=1):
    """Offsets of every occurrence of pattern fully inside the ranges, at the alignment."""
    hits = []
    for begin, end in ranges:
        at = buf.find(pattern, begin, end)
        while at != -1:
            if at % alignment == 0:
                hits.append(at)
            at = buf.find(pattern, at + 1, end)
    return hits


def _string_start(buf, offset):
    """Start of the C string containing offset (walks back over printable bytes)."""
    while offset > 0 and 0x20 <= buf[offset - 1] <= 0x7E:
        offset -= 1
    return offset


def _rip_refs(buf, begin, end, targets):
    """Positions in [begin, end) of a disp32 (after a RIP ModRM byte, ending the instruction) that points at one of
    the targets (a set of offsets)."""
    refs = []
    if not targets:
        return refs
    unpack = struct.unpack_from
    for m in _RIP_MODRM.finditer(buf, max(begin - 1, 0), max(end - 4, 0)):
        at = m.start() + 1
        if at < begin:
            continue
        if at + 4 + unpack("<i", buf, at)[0] in targets:
            refs.append(at)
    return refs


def _callees(image, function, function_at):
    """Direct call targets (E8 rel32) in a function that start another function."""
    out = []
    buf, (begin, end) = image.buf, function
    at = buf.find(b"\xE8", begin, end - 4)
    while at != -1:
        target = at + 5 + struct.unpack_from("<i", buf, at + 1)[0]
        if target >= 0 and _inside(image.code, target):
            f = function_at(target)
            if f and f[0] == target:
                out.append(f)
        at = buf.find(b"\xE8", at + 1, end - 4)
    return out


def scan(image, function_at, max_functions=4000):
    """A report dict; report['sites'] lists the places to patch."""
    buf = image.buf
    report = {"anchors": 0, "anchor_refs": 0, "functions": 0, "float_constants": 0,
              "double_constants": 0, "sites": []}
    # 1. Anchor strings in data (whole C strings, so a log prefix also counts). Code may point at the hit itself when
    #    the byte before it happens to be printable.
    strings = set()
    for text in ANCHORS:
        for hit in _find(buf, image.data, text):
            strings.add(hit)
            strings.add(_string_start(buf, hit))
            report["anchors"] += 1
    # 2. Functions that reference them.
    functions, seen = [], set()
    for begin, end in image.code:
        for ref in _rip_refs(buf, begin, end, strings):
            report["anchor_refs"] += 1
            f = function_at(ref)
            if f and f[0] not in seen:
                seen.add(f[0])
                functions.append((f, 0))
    # 3. Two levels of direct callees (the far value may sit in a helper the view code calls).
    i = 0
    while i < len(functions) and len(functions) < max_functions:
        f, depth = functions[i]
        i += 1
        if depth >= 2:
            continue
        for callee in _callees(image, f, function_at):
            if len(functions) >= max_functions:
                break
            if callee[0] not in seen:
                seen.add(callee[0])
                functions.append((callee, depth + 1))
    report["functions"] = len(functions)
    # 4. 10000 in those functions: immediates (unaligned) or references to aligned constants.
    floats = set(_find(buf, image.data, FAR_FLOAT, 4))
    doubles = set(_find(buf, image.data, FAR_DOUBLE, 8))
    report["float_constants"], report["double_constants"] = len(floats), len(doubles)
    sites = []
    for (begin, end), depth in functions:
        for at in _find(buf, [(begin, end)], FAR_FLOAT):
            sites.append({"offset": at, "function": begin, "kind": "float-imm", "depth": depth})
        for at in _find(buf, [(begin, end)], FAR_DOUBLE):
            sites.append({"offset": at, "function": begin, "kind": "double-imm", "depth": depth})
        for at in _rip_refs(buf, begin, end, floats):
            sites.append({"offset": at, "function": begin, "kind": "float-const", "depth": depth})
        for at in _rip_refs(buf, begin, end, doubles):
            sites.append({"offset": at, "function": begin, "kind": "double-const", "depth": depth})
    sites.sort(key=lambda s: s["offset"])
    report["sites"] = sites
    return report


def pick_game(processes):
    """(pid, exe name) of the game among processes [(pid, parent pid, exe name)], or None. The game is
    Bin64/BeamNG.drive.x64.exe; its CEF helpers (the UI) run under the same name as its children, and BeamNG.drive.exe
    is the 32-bit launcher in the game's folder (taking it first: "the game is not a 64-bit executable", the user
    2026-11-29). So: an x64 process whose parent is not one; the launcher's name only when there is no x64 at all."""
    x64 = [p for p in processes if p[2].lower() == GAME_EXES[0].lower()]
    if x64:
        pids = {p[0] for p in x64}
        main = [p for p in x64 if p[1] not in pids] or x64
        main.sort(key=lambda p: p[0])
        return main[0][0], main[0][2]
    other = [p for p in processes if p[2].lower() in (n.lower() for n in GAME_EXES[1:])]
    return (other[0][0], other[0][2]) if other else None


def make_function_at(entries):
    """function_at(offset) -> (begin, end) or None, from (begin, end) entries (.pdata)."""
    entries = sorted(e for e in entries if e[1] > e[0])
    begins = [e[0] for e in entries]

    def function_at(offset):
        i = bisect.bisect_right(begins, offset) - 1
        if i >= 0 and offset < entries[i][1]:
            return entries[i]
        return None
    return function_at


def synthetic_image():
    """(Image, function_at) of a made-up executable (BeamNG-VRS tests/m850_far_scan_test.cpp, plus a byte
    coincidence the ModRM filter must reject): sites at 0x2004 float-const, 0x2044 float-imm, 0x4004 double-const."""
    b = bytearray(b"\xCC" * 0x10000)

    def put(at, data):
        b[at:at + len(data)] = bytes(data)

    def put32(at, v):
        struct.pack_into("<i", b, at, v)

    def rip(at, target):
        put32(at, target - (at + 4))

    b[0x80FF] = 0
    put(0x8100, b"engine::OpenXrHelper::onRenderUpdate\0")
    put(0x9000, FAR_FLOAT)
    put(0x9008, FAR_DOUBLE)
    put(0x1010, [0x48, 0x8D, 0x0D])                         # A: lea rcx, [anchor] ; call B
    rip(0x1013, 0x8100)
    put(0x1020, [0xE8])
    put32(0x1021, 0x2000 - (0x1021 + 4))
    put(0x2000, [0xF3, 0x0F, 0x10, 0x05])                   # B: movss xmm0, [10000.f] ...
    rip(0x2004, 0x9000)
    put(0x2040, [0xC7, 0x44, 0x24, 0x28])                   # ... mov dword [rsp+28h], 10000.f ; call C2
    put(0x2044, FAR_FLOAT)
    put(0x2050, [0xE8])
    put32(0x2051, 0x4000 - (0x2051 + 4))
    put(0x4000, [0xF2, 0x0F, 0x10, 0x0D])                   # C2 (depth 2): movsd xmm1, [10000.0]
    rip(0x4004, 0x9008)
    put(0x3000, [0xF3, 0x0F, 0x10, 0x05])                   # D: 10000.f, never reached from the anchors
    rip(0x3004, 0x9000)
    rip(0x2080, 0x9000)                                     # bytes pointing at 10000.f without a ModRM byte
    function_at = make_function_at([(0x1000, 0x1100), (0x2000, 0x2100), (0x3000, 0x3100), (0x4000, 0x4100)])
    return Image(b, code=[(0x1000, 0x8000)], data=[(0x8000, 0x10000)]), function_at


# --- Windows: the running game --------------------------------------------------------------------------------------
class GameError(Exception):
    pass


if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")

    PROCESS_VM_OPERATION, PROCESS_VM_READ, PROCESS_VM_WRITE = 0x0008, 0x0010, 0x0020
    PROCESS_QUERY_INFORMATION, PROCESS_SUSPEND_RESUME = 0x0400, 0x0800
    MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, MEM_FREE = 0x1000, 0x2000, 0x8000, 0x10000
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY = 0x01, 0x02, 0x04, 0x08
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD = 0x20, 0x40, 0x80, 0x100
    READABLE = (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY)
    IMAGE_SCN_MEM_DISCARDABLE, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ = 0x02000000, 0x20000000, 0x40000000
    TH32CS_SNAPPROCESS, TH32CS_SNAPMODULE, TH32CS_SNAPMODULE32 = 0x2, 0x8, 0x10
    INVALID_HANDLE = ctypes.c_void_p(-1).value

    class MEMORY_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                    ("AllocationProtect", wt.DWORD), ("PartitionId", wt.WORD), ("RegionSize", ctypes.c_size_t),
                    ("State", wt.DWORD), ("Protect", wt.DWORD), ("Type", wt.DWORD)]

    class SYSTEM_INFO(ctypes.Structure):
        _fields_ = [("wProcessorArchitecture", wt.WORD), ("wReserved", wt.WORD), ("dwPageSize", wt.DWORD),
                    ("lpMinimumApplicationAddress", ctypes.c_void_p), ("lpMaximumApplicationAddress", ctypes.c_void_p),
                    ("dwActiveProcessorMask", ctypes.c_size_t), ("dwNumberOfProcessors", wt.DWORD),
                    ("dwProcessorType", wt.DWORD), ("dwAllocationGranularity", wt.DWORD),
                    ("wProcessorLevel", wt.WORD), ("wProcessorRevision", wt.WORD)]

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                    ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", wt.LONG), ("dwFlags", wt.DWORD),
                    ("szExeFile", wt.WCHAR * 260)]

    class MODULEENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wt.DWORD), ("th32ModuleID", wt.DWORD), ("th32ProcessID", wt.DWORD),
                    ("GlblcntUsage", wt.DWORD), ("ProccntUsage", wt.DWORD), ("modBaseAddr", ctypes.c_void_p),
                    ("modBaseSize", wt.DWORD), ("hModule", wt.HMODULE), ("szModule", wt.WCHAR * 256),
                    ("szExePath", wt.WCHAR * 260)]

    def _sig(fn, res, *args):
        fn.restype, fn.argtypes = res, list(args)

    _sig(k32.OpenProcess, wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
    _sig(k32.CloseHandle, wt.BOOL, wt.HANDLE)
    _sig(k32.ReadProcessMemory, wt.BOOL, wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_size_t))
    _sig(k32.WriteProcessMemory, wt.BOOL, wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_size_t))
    _sig(k32.VirtualQueryEx, ctypes.c_size_t, wt.HANDLE, ctypes.c_void_p, ctypes.POINTER(MEMORY_BASIC_INFORMATION),
         ctypes.c_size_t)
    _sig(k32.VirtualProtectEx, wt.BOOL, wt.HANDLE, ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, ctypes.POINTER(wt.DWORD))
    _sig(k32.VirtualAllocEx, ctypes.c_void_p, wt.HANDLE, ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD)
    _sig(k32.VirtualFreeEx, wt.BOOL, wt.HANDLE, ctypes.c_void_p, ctypes.c_size_t, wt.DWORD)
    _sig(k32.FlushInstructionCache, wt.BOOL, wt.HANDLE, ctypes.c_void_p, ctypes.c_size_t)
    _sig(k32.GetProcessTimes, wt.BOOL, wt.HANDLE, ctypes.POINTER(wt.FILETIME), ctypes.POINTER(wt.FILETIME),
         ctypes.POINTER(wt.FILETIME), ctypes.POINTER(wt.FILETIME))
    _sig(k32.GetSystemInfo, None, ctypes.POINTER(SYSTEM_INFO))
    _sig(k32.CreateToolhelp32Snapshot, wt.HANDLE, wt.DWORD, wt.DWORD)
    _sig(k32.Process32FirstW, wt.BOOL, wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    _sig(k32.Process32NextW, wt.BOOL, wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    _sig(k32.Module32FirstW, wt.BOOL, wt.HANDLE, ctypes.POINTER(MODULEENTRY32W))
    _sig(k32.Module32NextW, wt.BOOL, wt.HANDLE, ctypes.POINTER(MODULEENTRY32W))
    _sig(ntdll.NtSuspendProcess, ctypes.c_long, wt.HANDLE)
    _sig(ntdll.NtResumeProcess, ctypes.c_long, wt.HANDLE)

    def find_game():
        """(pid, exe name) of the running game, or None."""
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == INVALID_HANDLE:
            raise GameError(f"cannot list processes (error {ctypes.get_last_error()})")
        found = []
        try:
            entry = PROCESSENTRY32W(dwSize=ctypes.sizeof(PROCESSENTRY32W))
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                if entry.szExeFile.lower() in (n.lower() for n in GAME_EXES):
                    found.append((entry.th32ProcessID, entry.th32ParentProcessID, entry.szExeFile))
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        return pick_game(found)

    def list_modules(pid):
        """[(name, base)] of the process's modules; the first is the executable."""
        for _ in range(20):         # (ERROR_BAD_LENGTH while the process is still loading)
            snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
            if snap != INVALID_HANDLE:
                break
            time.sleep(0.25)
        else:
            raise GameError(f"cannot list the game's modules (error {ctypes.get_last_error()}); if BeamNG runs as "
                            "administrator, the world server must too")
        try:
            out = []
            entry = MODULEENTRY32W(dwSize=ctypes.sizeof(MODULEENTRY32W))
            ok = k32.Module32FirstW(snap, ctypes.byref(entry))
            while ok:
                out.append((entry.szModule, entry.modBaseAddr))
                ok = k32.Module32NextW(snap, ctypes.byref(entry))
            return out
        finally:
            k32.CloseHandle(snap)

    class Game:
        """An open handle to the running game, with memory helpers."""

        def __init__(self, write):
            found = find_game()
            if not found:
                raise GameError("BeamNG.drive is not running")
            self.pid, self.exe = found
            access = PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
            if write:
                access |= PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_SUSPEND_RESUME
            self.h = k32.OpenProcess(access, False, self.pid)
            if not self.h:
                raise GameError(f"cannot open the game process (error {ctypes.get_last_error()}); if BeamNG runs as "
                                "administrator, the world server must too")
            modules = list_modules(self.pid)
            if not modules:
                raise GameError("the game has no modules yet; try again in a few seconds")
            self.base = modules[0][1]
            self.modules = [m[0].lower() for m in modules]
            created, t1, t2, t3 = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
            k32.GetProcessTimes(self.h, ctypes.byref(created), ctypes.byref(t1), ctypes.byref(t2), ctypes.byref(t3))
            self.created = (created.dwHighDateTime << 32) | created.dwLowDateTime

        def close(self):
            if self.h:
                k32.CloseHandle(self.h)
                self.h = None

        def read(self, address, size):
            buf = ctypes.create_string_buffer(size)
            done = ctypes.c_size_t()
            if not k32.ReadProcessMemory(self.h, address, buf, size, ctypes.byref(done)) or done.value != size:
                return None
            return buf.raw

        def read_into(self, target, offset, address, size):
            view = (ctypes.c_char * size).from_buffer(target, offset)
            done = ctypes.c_size_t()
            ok = k32.ReadProcessMemory(self.h, address, view, size, ctypes.byref(done)) and done.value == size
            del view
            return ok

        def write(self, address, data):
            done = ctypes.c_size_t()
            return (bool(k32.WriteProcessMemory(self.h, address, data, len(data), ctypes.byref(done)))
                    and done.value == len(data))

        def protect(self, address, size, protection):
            old = wt.DWORD()
            if not k32.VirtualProtectEx(self.h, address, size, protection, ctypes.byref(old)):
                return None
            return old.value

        def write_code(self, address, data):
            """Unprotect, write, restore the old protection, flush the instruction cache."""
            old = self.protect(address, len(data), PAGE_EXECUTE_READWRITE)
            if old is None:
                return False
            ok = self.write(address, data)
            self.protect(address, len(data), old)
            k32.FlushInstructionCache(self.h, address, len(data))
            return ok

        def write_slot(self, slot, distance):
            old = self.protect(slot, 16, PAGE_READWRITE)
            if old is None:
                return False
            ok = self.write(slot, struct.pack("<f", distance) + b"\0" * 4 + struct.pack("<d", distance))
            self.protect(slot, 16, PAGE_READONLY)
            return ok

        def free(self, address):
            k32.VirtualFreeEx(self.h, address, 0, MEM_RELEASE)

        def query(self, address):
            m = MEMORY_BASIC_INFORMATION()
            if not k32.VirtualQueryEx(self.h, address, ctypes.byref(m), ctypes.sizeof(m)):
                return None
            return m

        def suspended(self):
            game = self

            class _Suspended:
                def __enter__(self):
                    if ntdll.NtSuspendProcess(game.h) != 0:
                        raise GameError("cannot pause the game for patching")

                def __exit__(self, *exc):
                    ntdll.NtResumeProcess(game.h)
            return _Suspended()

        def readable_ranges(self, begin, end):
            """Committed, readable (no guard / no-access) regions of [begin, end) as RVA ranges."""
            out, at = [], begin
            while at < end:
                m = self.query(self.base + at)
                if not m:
                    break
                region_end = min(end, (m.BaseAddress or 0) + m.RegionSize - self.base)
                if region_end <= at:
                    break
                if m.State == MEM_COMMIT and not (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) and (m.Protect & READABLE):
                    if out and out[-1][1] == at:
                        out[-1] = (out[-1][0], region_end)
                    else:
                        out.append((at, region_end))
                at = region_end
            return out

        def load_image(self):
            """(Image, function_at, exe stamp) for the game's executable as it is in memory."""
            head = self.read(self.base, 0x1000)
            if not head or head[:2] != b"MZ":
                raise GameError("no executable image at the game's base address")
            nt = struct.unpack_from("<I", head, 0x3C)[0]
            if nt + 0x200 > len(head) or head[nt:nt + 4] != b"PE\0\0":
                raise GameError("no PE header in the game's image")
            sections, stamp = struct.unpack_from("<HI", head, nt + 6)
            opt_size = struct.unpack_from("<H", head, nt + 20)[0]
            opt = nt + 24
            if struct.unpack_from("<H", head, opt)[0] != 0x20B:
                raise GameError("the game is not a 64-bit executable")
            size_of_image = struct.unpack_from("<I", head, opt + 56)[0]
            pdata_rva, pdata_size = struct.unpack_from("<II", head, opt + 112 + 3 * 8)
            table = opt + opt_size
            if table + sections * 40 > len(head):
                raise GameError("section table outside the first page")
            buf = bytearray(size_of_image)
            code, data = [], []
            for i in range(sections):
                s = table + i * 40
                vsize, vaddr, raw = struct.unpack_from("<III", head, s + 8)
                flags = struct.unpack_from("<I", head, s + 36)[0]
                begin, end = vaddr, min(size_of_image, vaddr + (vsize or raw))
                if flags & IMAGE_SCN_MEM_EXECUTE:
                    target = code
                elif flags & IMAGE_SCN_MEM_READ and not flags & IMAGE_SCN_MEM_DISCARDABLE:
                    target = data
                else:
                    continue
                for rb, re_ in self.readable_ranges(begin, end):
                    chunk = 16 << 20
                    ok = True
                    for at in range(rb, re_, chunk):
                        n = min(chunk, re_ - at)
                        ok = self.read_into(buf, at, self.base + at, n) and ok
                    if ok:
                        target.append((rb, re_))
            if not pdata_rva or not pdata_size:
                raise GameError("the game's image has no unwind table (.pdata)")
            pdata = self.read(self.base + pdata_rva, pdata_size)
            if not pdata:
                raise GameError("cannot read the game's unwind table (.pdata)")
            entries = [(b, e) for b, e, _ in struct.iter_unpack("<III", pdata[:pdata_size - pdata_size % 12])]
            return Image(buf, code, data), make_function_at(entries), stamp

        def allocate_near(self, image_end):
            """A page within +-1 GB of the image, so a disp32 reaches it (as BeamNG-VRS does)."""
            info = SYSTEM_INFO()
            k32.GetSystemInfo(ctypes.byref(info))
            gran, page, reach = info.dwAllocationGranularity, info.dwPageSize, 1 << 30
            image_begin = self.base
            low = image_begin - reach if image_begin > reach else gran
            high = image_end + reach
            at = image_end
            while at < high:
                m = self.query(at)
                if not m:
                    break
                region_begin = m.BaseAddress or 0
                region_end = region_begin + m.RegionSize
                if m.State == MEM_FREE:
                    candidate = (max(region_begin, at) + gran - 1) // gran * gran
                    if candidate + page <= region_end and candidate + page <= high:
                        p = k32.VirtualAllocEx(self.h, candidate, page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                        if p:
                            return p
                if region_end <= at:
                    break
                at = region_end
            at = image_begin
            while at > low:
                m = self.query(at - 1)
                if not m:
                    break
                region_begin = m.BaseAddress or 0
                region_end = min(region_begin + m.RegionSize, at)
                if m.State == MEM_FREE and region_end >= page:
                    candidate = (region_end - page) // gran * gran
                    if candidate >= region_begin and candidate >= low:
                        p = k32.VirtualAllocEx(self.h, candidate, page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                        if p:
                            return p
                if region_begin >= at:
                    break
                at = region_begin
            return None


# --- the state file: what was patched in which game process ---------------------------------------------------------
def load_state(game, path=None):
    try:
        with open(path or STATE_FILE, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError):
        return None
    if (state.get("pid"), state.get("created"), state.get("base")) == (game.pid, game.created, game.base):
        return state
    return None             # (an earlier game session: that process is gone, so are its patches)


def save_state(state, path=None):
    path = path or STATE_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def delete_state(path=None):
    try:
        os.remove(path or STATE_FILE)
    except OSError:
        pass


def value_bytes(kind, distance):
    return struct.pack("<f", distance) if kind == "float-imm" else struct.pack("<d", distance)


# --- patching (a Game: the Windows one, or a test's) -----------------------------------------------------------------
def _beamng_vrs(game):
    return "beamng_eyeprobe.dll" in game.modules or "beamng_vrs.dll" in game.modules


def first_patch(game, image, sites, distance):
    """(patched sites, slot): the scan's sites pointed at distance, the game paused for the writes."""
    slot = None
    if any(s["kind"].endswith("const") for s in sites):
        slot = game.allocate_near(game.base + image.size)
        if slot and not game.write_slot(slot, distance):
            game.free(slot)
            slot = None
    patched = []
    with game.suspended():
        for s in sites:
            size = 8 if s["kind"] == "double-imm" else 4
            address = game.base + s["offset"]
            original = bytes(image.buf[s["offset"]:s["offset"] + size])
            if game.read(address, size) != original:
                continue                        # (changed since the scan)
            if s["kind"].endswith("imm"):
                new = value_bytes(s["kind"], distance)
            else:
                if not slot:
                    continue
                target = slot if s["kind"] == "float-const" else slot + 8
                delta = target - (address + 4)
                if not -(1 << 31) <= delta < (1 << 31):
                    continue
                new = struct.pack("<i", delta)
            if game.write_code(address, new):
                patched.append({"rva": s["offset"], "kind": s["kind"], "original": original.hex(), "written": new.hex()})
    if slot and not any(p["kind"].endswith("const") for p in patched):
        game.free(slot)
        slot = None
    return patched, slot


def live_update(game, state, distance):
    """Sites changed to distance (only what the first patch wrote: the slot and the immediates)."""
    changed = 0
    with game.suspended():
        if state["slot"] and game.write_slot(state["slot"], distance):
            changed += sum(1 for p in state["sites"] if p["kind"].endswith("const"))
        for p in state["sites"]:
            if not p["kind"].endswith("imm"):
                continue
            address = game.base + p["rva"]
            written = bytes.fromhex(p["written"])
            if game.read(address, len(written)) != written:
                continue                        # (not what we wrote)
            new = value_bytes(p["kind"], distance)
            if game.write_code(address, new):
                p["written"] = new.hex()
                changed += 1
    state["distance"] = distance
    return changed


def restore(game, state):
    """(sites restored, all of them): the originals written back where ours still stand."""
    restored, kept_const = 0, False
    with game.suspended():
        for p in state["sites"]:
            address = game.base + p["rva"]
            written, original = bytes.fromhex(p["written"]), bytes.fromhex(p["original"])
            if game.read(address, len(written)) == written and game.write_code(address, original):
                restored += 1
            else:
                kept_const |= p["kind"].endswith("const")
    if state["slot"] and not kept_const:
        game.free(state["slot"])
    return restored, restored == len(state["sites"])


def apply_to(game, distance, state_path=None, max_sites=MAX_SITES):
    """{"ok", "sites", "message"}: the VR draw distance of game set to distance (m), or the game's own back (None)."""
    state = load_state(game, state_path)
    if distance is None:
        if not state:
            delete_state(state_path)
            return {"ok": True, "sites": 0, "message": "the game's own VR draw distance (10 km)"}
        restored, whole = restore(game, state)
        if whole:
            delete_state(state_path)
        else:
            save_state(state, state_path)
        return {"ok": whole, "sites": restored,
                "message": f"the game's own 10 km back ({restored} of {len(state['sites'])} places)"}
    if not MIN_DISTANCE <= distance <= MAX_DISTANCE:
        return {"ok": False, "sites": 0, "message": f"the distance must be {MIN_DISTANCE} to {MAX_DISTANCE} m"}
    if state:
        changed = live_update(game, state, distance)
        save_state(state, state_path)
        return {"ok": changed > 0, "sites": changed, "message": f"VR draw distance {distance / 1000:.0f} km"
                + ("" if changed else ": the earlier patch is gone, nothing changed")}
    if _beamng_vrs(game):
        return {"ok": False, "sites": 0, "message": "BeamNG-VRS is loaded in the game and sets the distance itself"}
    t = time.perf_counter()
    image, function_at, stamp = game.load_image()
    report = scan(image, function_at)
    sites = report["sites"]
    log.info("VR far scan: %s pid %s, exe stamp %08x: %d anchors, %d refs, %d functions, %d sites (%.1f s)",
             game.exe, game.pid, stamp, report["anchors"], report["anchor_refs"], report["functions"], len(sites),
             time.perf_counter() - t)
    for s in sites:
        log.info("VR far site %s rva 0x%x function 0x%x depth %d", s["kind"], s["offset"], s["function"], s["depth"])
    if not sites:
        return {"ok": False, "sites": 0, "message": "this game version's VR code was not recognised: nothing changed"}
    if len(sites) > max_sites:
        return {"ok": False, "sites": 0, "message": f"{len(sites)} matches, more than the {max_sites} expected: "
                "nothing changed (a game update may have moved the code)"}
    patched, slot = first_patch(game, image, sites, distance)
    if not patched:
        return {"ok": False, "sites": 0, "message": "no place could be patched: nothing changed"}
    save_state({"pid": game.pid, "created": game.created, "base": game.base, "exe_stamp": stamp,
                "distance": distance, "slot": slot, "sites": patched}, state_path)
    return {"ok": True, "sites": len(patched),
            "message": f"VR draw distance {distance / 1000:.0f} km ({len(patched)} of {len(sites)} places)"}


def apply(distance):
    """apply_to the running game (Windows; one at a time): {"ok", "sites", "message"}. distance None or 0: the
    game's own 10 km."""
    distance = float(distance) if distance else None
    if sys.platform != "win32":
        return {"ok": distance is None, "sites": 0, "message": "the VR draw distance is set on Windows only"}
    with _lock:
        try:
            game = Game(write=True)
        except GameError as e:
            return {"ok": False, "sites": 0, "message": str(e)}
        try:
            return apply_to(game, distance)
        except GameError as e:
            return {"ok": False, "sites": 0, "message": str(e)}
        finally:
            game.close()


# --- by hand ---------------------------------------------------------------------------------------------------------
def selftest():
    image, function_at = synthetic_image()
    r = scan(image, function_at)
    got = [(s["offset"], s["kind"]) for s in r["sites"]]
    assert got == [(0x2004, "float-const"), (0x2044, "float-imm"), (0x4004, "double-const")], got
    print("selftest passed: anchors, call depth, 10000 sites, ModRM filter")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="BeamNG.drive VR draw distance (based on BeamNG-VRS).")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="find the places in the running game; change nothing")
    p = sub.add_parser("set", help="set the VR draw distance in metres")
    p.add_argument("distance", type=float, help=f"{MIN_DISTANCE} to {MAX_DISTANCE} (the game's own: 10000)")
    sub.add_parser("restore", help="the game's own 10000 m back")
    sub.add_parser("selftest", help="the scanner on synthetic data (no game needed)")
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return 0
    if sys.platform != "win32":
        print("This needs Windows (the game runs there).")
        return 1
    if a.command == "scan":
        try:
            game = Game(write=False)
        except GameError as e:
            print(f"Error: {e}")
            return 1
        try:
            image, function_at, stamp = game.load_image()
            sites = scan(image, function_at)["sites"]
            print(f"{game.exe} pid {game.pid}, exe stamp {stamp:08x}: {len(sites)} sites")
            for s in sites:
                print(f"  {s['kind']:<12} rva=0x{s['offset']:x} function=0x{s['function']:x} depth={s['depth']}")
            return 0
        finally:
            game.close()
    r = apply(a.distance if a.command == "set" else None)
    print(r["message"])
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
