"""Root-owned Unix-socket broker; only source bytes cross the solver boundary."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import socketserver
import struct
import sys

import candidate_budget as budget

ROOT = Path('/opt/kb-budget')
SOCKET = ROOT / 'submit.sock'
CONFIG = ROOT / 'config.json'
LEDGER = ROOT / 'ledger'
MAX_REQUEST = 4 * 1024 * 1024
SOLVER_UID = 2001


def dispatch(request, uid):
    if uid not in (0, SOLVER_UID):
        raise PermissionError('Only the solver can request metered evaluation')
    if not isinstance(request, dict):
        raise ValueError('Expected request object')
    operation = request.get('operation')
    if operation == 'submit':
        if set(request) != {'operation', 'source'} or not isinstance(request['source'], str):
            raise ValueError('Submit accepts only source bytes, not commands or evaluator options')
        if (ROOT / 'closed').exists():
            raise budget.BudgetError('Target window is closed')
        # Serial server; this root-owned staging path cannot race with solver edits.
        path = ROOT / 'submitted.py'
        budget.atomic_bytes(path, request['source'].encode('utf-8'))
        return budget.submit(CONFIG, LEDGER, path)
    if operation == 'info' and set(request) == {'operation'}:
        return json.loads((ROOT / 'info.json').read_text())
    if operation in ('status', 'recover') and set(request) <= {'operation', 'attempt_id'}:
        return budget.status(CONFIG, LEDGER, request.get('attempt_id'))
    raise ValueError('Unsupported request')


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            _, uid, _ = struct.unpack('3i', self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            raw = self.rfile.readline(MAX_REQUEST + 1)
            if len(raw) > MAX_REQUEST or not raw.endswith(b'\n'):
                raise ValueError('Request is too large or incomplete')
            value = dispatch(json.loads(raw), uid)
            reply = {'ok': True, 'result': value}
        except Exception as exc:
            reply = {'ok': False, 'error_type': type(exc).__name__, 'message': str(exc)}
        try:
            self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b'\n')
        except (BrokenPipeError, ConnectionResetError):
            pass  # Client departure never refunds a reserved attempt.


def serve():
    if os.getuid() != 0:
        raise PermissionError('Broker must be started by the root controller')
    os.umask(0o022)
    # Initialize durable zero-use evidence before the solver runs.
    config, fingerprint = budget.load_config(CONFIG)
    with budget.locked(LEDGER) as root:
        ledger = budget._ledger(root, config, fingerprint)
        budget.atomic_json(root / 'ledger.json', ledger)
    # Worker can read immutable inputs but cannot mutate the ledger.
    LEDGER.chmod(0o755)
    SOCKET.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCKET), Handler) as server:
        os.chown(SOCKET, SOLVER_UID, SOLVER_UID)
        SOCKET.chmod(0o600)
        server.serve_forever(poll_interval=0.1)


def client(argv=None):
    p = argparse.ArgumentParser(description='Metered evaluator; GPU access is broker-only')
    sub = p.add_subparsers(dest='operation', required=True)
    sub.add_parser('info')
    sub.add_parser('status')
    recover = sub.add_parser('recover'); recover.add_argument('attempt_id', nargs='?')
    submit = sub.add_parser('submit'); submit.add_argument('path', nargs='?', default='/workspace/model_new.py')
    args = p.parse_args(argv)
    request = {'operation': args.operation}
    if args.operation == 'submit':
        content = Path(args.path).read_bytes()
        if len(content) > MAX_REQUEST // 2:
            p.error('Candidate source exceeds the size limit')
        request['source'] = content.decode('utf-8')
    if args.operation == 'recover' and args.attempt_id:
        request['attempt_id'] = args.attempt_id
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(240)
        sock.connect(str(SOCKET))
        sock.sendall(json.dumps(request).encode() + b'\n')
        with sock.makefile('rb') as stream:
            reply = json.loads(stream.readline(16 * 1024 * 1024))
    if reply.get('ok') is not True:
        print(json.dumps(reply)); return 2
    print(json.dumps(reply['result'], ensure_ascii=False))
    return 0


if __name__ == '__main__':
    if sys.argv[1:] == ['serve']:
        serve()
    else:
        raise SystemExit(client())
