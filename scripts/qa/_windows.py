"""Small Win32 adapter for owned processes and local resource checks."""

import ctypes
from ctypes import wintypes as win
import errno
from contextlib import contextmanager
import msvcrt
import os
import socket

kernel = ctypes.WinDLL("kernel32", use_last_error=True)
SIZE = ctypes.c_size_t
PTR = ctypes.c_void_p
HANDLE = win.HANDLE
DWORD = win.DWORD


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("ProcessTime", ctypes.c_int64), ("JobTime", ctypes.c_int64), ("Flags", DWORD),
        ("MinWorkingSet", SIZE), ("MaxWorkingSet", SIZE), ("ActiveLimit", DWORD),
        ("Affinity", SIZE), ("Priority", DWORD), ("Scheduling", DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("Basic", BasicLimits), ("IoCounters", ctypes.c_uint64 * 6),
        ("ProcessMemory", SIZE), ("JobMemory", SIZE),
        ("PeakProcessMemory", SIZE), ("PeakJobMemory", SIZE),
    ]


class Accounting(ctypes.Structure):
    _fields_ = [
        ("Times", ctypes.c_int64 * 4), ("PageFaults", DWORD),
        ("Total", DWORD), ("Active", DWORD), ("Terminated", DWORD),
    ]


class StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", DWORD), ("Reserved", PTR), ("Desktop", PTR), ("Title", PTR),
        ("X", DWORD), ("Y", DWORD), ("XSize", DWORD), ("YSize", DWORD),
        ("XCount", DWORD), ("YCount", DWORD), ("Fill", DWORD), ("Flags", DWORD),
        ("ShowWindow", win.WORD), ("ReservedSize", win.WORD), ("ReservedBytes", PTR),
        ("Stdin", HANDLE), ("Stdout", HANDLE), ("Stderr", HANDLE),
    ]


class StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", StartupInfo), ("Attributes", PTR)]


class ProcessInfo(ctypes.Structure):
    _fields_ = [("Process", HANDLE), ("Thread", HANDLE), ("Pid", DWORD), ("Tid", DWORD)]


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("Length", DWORD), ("Load", DWORD), ("TotalPhysical", ctypes.c_uint64),
        ("AvailablePhysical", ctypes.c_uint64), ("OtherMemory", ctypes.c_uint64 * 5),
    ]


def api(name, result, *arguments):
    function = getattr(kernel, name)
    function.restype = result
    function.argtypes = arguments
    return function


create_job = api("CreateJobObjectW", HANDLE, PTR, win.LPCWSTR)
open_job = api("OpenJobObjectW", HANDLE, DWORD, win.BOOL, win.LPCWSTR)
set_job = api("SetInformationJobObject", win.BOOL, HANDLE, ctypes.c_int, PTR, DWORD)
query_job = api("QueryInformationJobObject", win.BOOL, HANDLE, ctypes.c_int, PTR, DWORD, PTR)
terminate_job = api("TerminateJobObject", win.BOOL, HANDLE, win.UINT)
close_handle = api("CloseHandle", win.BOOL, HANDLE)
initialize_attributes = api("InitializeProcThreadAttributeList", win.BOOL, PTR, DWORD, DWORD, ctypes.POINTER(SIZE))
update_attribute = api("UpdateProcThreadAttribute", win.BOOL, PTR, DWORD, SIZE, PTR, SIZE, PTR, PTR)
delete_attributes = api("DeleteProcThreadAttributeList", None, PTR)
create_process = api(
    "CreateProcessW", win.BOOL, win.LPCWSTR, win.LPWSTR, PTR, PTR, win.BOOL,
    DWORD, PTR, win.LPCWSTR, ctypes.POINTER(StartupInfoEx), ctypes.POINTER(ProcessInfo),
)
wait_handle = api("WaitForSingleObject", DWORD, HANDLE, DWORD)
get_exit = api("GetExitCodeProcess", win.BOOL, HANDLE, ctypes.POINTER(DWORD))
memory_status = api("GlobalMemoryStatusEx", win.BOOL, ctypes.POINTER(MemoryStatus))

get_tcp_table = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
get_tcp_table.argtypes = (PTR, ctypes.POINTER(DWORD), win.BOOL, DWORD, ctypes.c_int, DWORD)
get_tcp_table.restype = DWORD

JOB_OBJECT_QUERY = 0x0004
JOB_OBJECT_BASIC_ACCOUNTING = 1
JOB_OBJECT_EXTENDED_LIMIT = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
STARTF_USESTDHANDLES = 0x0100
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_NO_WINDOW = 0x08000000
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
ERROR_FILE_NOT_FOUND = 2
ERROR_ALREADY_EXISTS = 183
ERROR_INSUFFICIENT_BUFFER = 122
TCP_TABLE_OWNER_PID_LISTENER = 3


class TcpListener(ctypes.Structure):
    _fields_ = [(field, DWORD) for field in
                ("State", "LocalAddress", "LocalPort", "RemoteAddress", "RemotePort", "OwnerPid")]


def require(success):
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())
    return success


def available_memory():
    info = MemoryStatus()
    info.Length = ctypes.sizeof(info)
    require(memory_status(ctypes.byref(info)))
    return info.AvailablePhysical


def listening_ports(ports):
    """Read the IPv4 listening table without counting connections in TIME_WAIT."""
    size = DWORD(0)
    buffer = None
    for _ in range(4):
        error = get_tcp_table(buffer, ctypes.byref(size), False, socket.AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0)
        if error == 0:
            break
        if error != ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(error)
        buffer = ctypes.create_string_buffer(size.value)
    else:
        raise ctypes.WinError(error)
    count = DWORD.from_buffer(buffer).value
    rows = (TcpListener * count).from_buffer(buffer, ctypes.sizeof(DWORD))
    active = {socket.ntohs(row.LocalPort & 0xffff) for row in rows}
    return [port for port in ports if port in active]


@contextmanager
def try_lock(path):
    """Hold a single byte-range lock until the owning handle closes."""
    with path.open("a+b", buffering=0) as file:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
        else:
            yield True


def active_processes(job):
    info = Accounting()
    require(query_job(job, JOB_OBJECT_BASIC_ACCOUNTING, ctypes.byref(info), ctypes.sizeof(info), None))
    return info.Active


def prior_job_active(name):
    job = open_job(JOB_OBJECT_QUERY, False, name)
    if not job:
        error = ctypes.get_last_error()
        if error == ERROR_FILE_NOT_FOUND:
            return False
        raise ctypes.WinError(error)
    try:
        return active_processes(job) != 0
    finally:
        close_handle(job)


class OwnedJob:
    def __init__(self, name):
        ctypes.set_last_error(0)
        self.handle = require(create_job(None, name))
        try:
            if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
                raise RuntimeError("The run's Job Object already exists.")
            limits = ExtendedLimits()
            limits.Basic.Flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            require(set_job(self.handle, JOB_OBJECT_EXTENDED_LIMIT, ctypes.byref(limits), ctypes.sizeof(limits)))
        except BaseException:
            close_handle(self.handle)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        close_handle(self.handle)

    def start(self, executable, command_line, cwd, env, streams):
        handles = [msvcrt.get_osfhandle(file.fileno()) for file in streams]
        inherited = (HANDLE * len(handles))(*handles)
        jobs = (HANDLE * 1)(self.handle)
        size = SIZE()
        # The first call yields the allocation size for the two attributes.
        initialize_attributes(None, 2, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        require(initialize_attributes(attributes, 2, 0, ctypes.byref(size)))
        # The owner job and standard handles are attached before the process runs.
        try:
            require(update_attribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs,
                                     ctypes.sizeof(jobs), None, None))
            require(update_attribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                     ctypes.sizeof(inherited), None, None))
            startup = StartupInfoEx()
            startup.StartupInfo.cb = ctypes.sizeof(startup)
            startup.StartupInfo.Flags = STARTF_USESTDHANDLES
            startup.StartupInfo.Stdin, startup.StartupInfo.Stdout, startup.StartupInfo.Stderr = handles
            startup.Attributes = ctypes.cast(attributes, PTR)
            block = ctypes.create_unicode_buffer("\0".join(f"{key}={env[key]}" for key in sorted(env, key=str.upper)) + "\0")
            process = ProcessInfo()
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            try:
                require(create_process(
                    str(executable), ctypes.create_unicode_buffer(command_line), None, None, True,
                    CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                    block, str(cwd), ctypes.byref(startup), ctypes.byref(process),
                ))
            finally:
                for handle in handles:
                    os.set_handle_inheritable(handle, False)
        finally:
            delete_attributes(attributes)
        close_handle(process.Thread)
        return OwnedProcess(process.Process, process.Pid)

    def active(self):
        return active_processes(self.handle)

    def terminate(self):
        require(terminate_job(self.handle, 1))


class OwnedProcess:
    def __init__(self, handle, pid):
        self.handle = handle
        self.pid = pid

    def __enter__(self):
        return self

    def __exit__(self, *_):
        close_handle(self.handle)

    def poll(self):
        state = wait_handle(self.handle, 0)
        if state == WAIT_TIMEOUT:
            return None
        if state != WAIT_OBJECT_0:
            raise ctypes.WinError(ctypes.get_last_error())
        code = DWORD()
        require(get_exit(self.handle, ctypes.byref(code)))
        return code.value
