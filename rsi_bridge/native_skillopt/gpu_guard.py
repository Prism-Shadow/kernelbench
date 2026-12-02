"""Linux process boundary for CPU-only solvers and isolated GPU evaluators.

The solver and all descendants inherit a seccomp denial of GPU device ioctls. The GPU
worker uses a different uid, cannot contact the broker, and cannot elevate.
This guards submitted-source evaluations, not arbitrary semantic variants
implemented inside one submitted GPU kernel.
"""
from __future__ import annotations
import argparse
import ast
import json
from pathlib import Path
import ctypes
import errno
import os
import sys

SOLVER_UID = 2001
WORKER_UID = 2002


def enter(role: str) -> None:
    if sys.platform != 'linux' or os.getuid() != 0:
        raise RuntimeError('GPU guard must be entered by the Linux controller as root')
    if role not in ('solver', 'worker'):
        raise ValueError('Unknown process role')
    libc = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    # Bounding-set removal persists across exec, including setuid executables.
    for cap in range(64):
        if libc.prctl(24, cap, 0, 0, 0) and ctypes.get_errno() != errno.EINVAL:
            raise OSError(ctypes.get_errno(), 'Cannot drop capability')
    uid = SOLVER_UID if role == 'solver' else WORKER_UID
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    if libc.prctl(38, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'Cannot set no_new_privs')
    context = sec.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW; unknown ABI fails closed.
    if not context:
        raise RuntimeError('Cannot initialize seccomp')
    denied = ['ptrace', 'process_vm_readv', 'process_vm_writev', 'pidfd_getfd',
              'mount', 'umount2', 'setns', 'unshare', 'bpf', 'perf_event_open',
              'io_uring_setup', 'io_uring_enter', 'io_uring_register']
    # Worker needs Unix sockets for CUDA/runtime, but cannot open network sockets.
    if role == 'worker':
        class ArgCompare(ctypes.Structure):
            _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                        ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]
        sec.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                               ctypes.c_uint, ctypes.POINTER(ArgCompare)]
        compare = ArgCompare(0, 1, 1, 0)  # socket domain != AF_UNIX
        if sec.seccomp_rule_add_array(context, 0x00050000 | errno.EPERM,
                sec.seccomp_syscall_resolve_name(b'socket'), 1, ctypes.byref(compare)):
            raise RuntimeError('Cannot restrict worker socket domain')
    try:
        for name in denied:
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number < 0:
                raise RuntimeError('Unknown required syscall: ' + name)
            if sec.seccomp_rule_add(context, 0x00050000 | (errno.ENOTTY if name == 'ioctl' else errno.EPERM), number, 0):
                raise RuntimeError('Cannot install syscall rule: ' + name)
        if sec.seccomp_load(context):
            raise RuntimeError('Cannot load seccomp filter')
    finally:
        sec.seccomp_release(context)
    if role == 'solver':
        restrict_device_ioctls(libc, sec.seccomp_syscall_resolve_name(b'ioctl'))
    os.environ['HOME'] = '/home/kbsolver' if role == 'solver' else '/home/kbworker'
    os.environ['USER'] = 'kbsolver' if role == 'solver' else 'kbworker'
    os.environ['LOGNAME'] = os.environ['USER']


def restrict_device_ioctls(libc, ioctl_number):
    # Device ioctls default to ENOTTY. Only exact terminal/pipe bookkeeping
    # commands are permitted; CUDA/NVML/UVM device commands are not on this list.
    import platform
    import termios
    if platform.machine() != 'x86_64' or ioctl_number != 16:
        raise RuntimeError('This audited ioctl filter supports x86_64 only')
    safe = {getattr(termios, name) for name in
            ('TCGETS', 'TCSETS', 'TCSETSW', 'TCSETSF', 'TIOCGPGRP', 'TIOCSPGRP',
             'TIOCGWINSZ', 'TIOCSWINSZ', 'FIONREAD', 'FIONBIO', 'FIOCLEX', 'FIONCLEX')}
    # Linux Unix98 PTY number/unlock operations (not device access).
    safe.update((0x80045430, 0x40045431, 0x80045432))
    class Instruction(ctypes.Structure):
        _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte),
                    ('jf', ctypes.c_ubyte), ('k', ctypes.c_uint32)]
    class Program(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ushort),
                    ('filter', ctypes.POINTER(Instruction))]
    ops = [(0x20, 0, 0, 0), (0x15, 1, 0, ioctl_number),
           (0x06, 0, 0, 0x7fff0000), (0x20, 0, 0, 24)]
    for request in sorted(safe):
        ops.extend([(0x15, 0, 1, request), (0x06, 0, 0, 0x7fff0000)])
    ops.append((0x06, 0, 0, 0x00050000 | errno.ENOTTY))
    array = (Instruction * len(ops))(*(Instruction(*op) for op in ops))
    program = Program(len(ops), array)
    if libc.prctl(22, 2, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), 'Cannot install device ioctl filter')


def candidate_policy(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None  # Existing evaluator reports syntax/compilation failure.
    forbidden = {'autotune', 'do_bench', 'do_bench_cudagraph', 'perf_counter',
                 'perf_counter_ns', 'elapsed_time', 'Event'}
    for node in ast.walk(tree):
        name = (node.attr if isinstance(node, ast.Attribute) else
                node.id if isinstance(node, ast.Name) else None)
        if name in forbidden:
            return 'Candidate-internal autotuning/timing is disabled: ' + name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(alias.name in forbidden for alias in node.names):
                return 'Candidate-internal autotuning/timing import is disabled'
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('role', choices=['solver', 'worker'])
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        p.error('A command is required')
    if a.role == 'worker':
        if len(command) < 4 or command[1] != '/opt/kernelbench/kb_eval_cli.py' or command[2] != 'bench':
            raise RuntimeError('Worker accepts only the fixed evaluator bench command')
        issue = candidate_policy(Path(command[3]).read_text())
        if issue:
            print(json.dumps({'compiled': False, 'correctness': False, 'error': issue}))
            raise SystemExit(1)
    enter(a.role)
    os.execvpe(command[0], command, os.environ)


if __name__ == '__main__':
    main()
