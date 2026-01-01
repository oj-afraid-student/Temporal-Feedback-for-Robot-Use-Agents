import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections import deque


class RpcChannel:
    def __init__(self, argv, env, cwd, stderr):
        self.process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
        )
        self.events = queue.Queue()
        self.pending = deque()
        self.serial = 0
        self.reader = threading.Thread(target=self._read_source, daemon=True)
        self.reader.start()

    def request(self, method, params, timeout=60):
        self.serial += 1
        self.send({'method': method, 'id': self.serial, 'params': params})
        deadline = time.monotonic() + timeout
        while True:
            envelope = self._read_packet(deadline)
            if 'method' in envelope:
                self.pending.append(envelope)
                continue
            if envelope.get('id') != self.serial:
                raise RuntimeError('Unexpected app-server response ID')
            if 'error' in envelope:
                raise RuntimeError(f'{method}: {envelope["error"]}')
            return envelope['result']

    def send(self, message):
        self.process.stdin.write(
            json.dumps(message, ensure_ascii=False).encode() + b'\n'
        )
        self.process.stdin.flush()

    def next_event(self, deadline):
        return self.pending.popleft() if self.pending else self._read_packet(deadline)

    def close(self):
        for signal_number, timeout in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
            try:
                os.killpg(self.process.pid, signal_number)
            except ProcessLookupError:
                break
            except PermissionError:
                if self.process.poll() is not None:
                    break
                raise
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            if signal_number == signal.SIGTERM:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            break
        self.process.wait()
        self.process.stdin.close()
        self.reader.join(timeout=3)
        self.process.stdout.close()

    def _read_source(self):
        try:
            for packet in self.process.stdout:
                self.events.put(json.loads(packet))
        except (OSError, ValueError) as error:
            self.events.put(error)
        finally:
            self.events.put(EOFError('Codex app-server closed its output'))

    def _read_packet(self, deadline):
        try:
            envelope = self.events.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as error:
            raise TimeoutError('No response from Codex app-server') from error
        if isinstance(envelope, Exception):
            raise envelope
        if 'method' in envelope and 'id' in envelope:
            self.send(
                {
                    'id': envelope['id'],
                    'error': {'code': -32601, 'message': 'Unavailable'},
                }
            )
            raise RuntimeError(f'Unexpected app-server request: {envelope["method"]}')
        return envelope
