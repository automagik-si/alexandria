import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener

import pynvml as nvml

ROOT = Path('/opt/alex-stt')
LIMIT_MIB = 30898  # preflight 28,448 MiB + 2,450 MiB
GUARD_LATCH = ROOT / 'guard-tripped'
client = build_opener(ProxyHandler({}))
stopping = False


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), message, flush=True)


def request_stop(*_):
    global stopping
    stopping = True


def check_voice():
    try:
        with client.open('http://127.0.0.1:8000/health', timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def monitor_voice(failed):
    while not stopping:
        if not check_voice():
            failed.set()
            return
        time.sleep(5)


def start_child():
    return subprocess.Popen(
        [sys.executable, '-m', 'uvicorn', 'server:app', '--host', '0.0.0.0', '--port', '8103',
         '--workers', '1', '--no-access-log', '--timeout-graceful-shutdown', '5'],
        stdin=subprocess.DEVNULL, start_new_session=True,
    )


def stop_child(child, immediate):
    if child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGKILL if immediate else signal.SIGTERM)
    try:
        child.wait(timeout=7)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def supervise():
    if GUARD_LATCH.exists():
        log('guard remains latched')
        return
    nvml.nvmlInit()
    gpu = nvml.nvmlDeviceGetHandleByIndex(0)
    child = None
    peak = 0
    next_start = 0.0
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    voice_failed = threading.Event()
    if not check_voice():
        GUARD_LATCH.write_text('alex-voice health preflight failed\n')
        log('guard tripped: alex-voice health preflight failed')
        return
    threading.Thread(target=monitor_voice, args=(voice_failed,), daemon=True).start()
    try:
        while not stopping:
            used = nvml.nvmlDeviceGetMemoryInfo(gpu, nvml.nvmlMemory_v2).used // 1024**2
            if used > peak:
                peak = used
                (ROOT / 'peak-mib').write_text(f'{peak}\n')
                log(f'GPU 0 peak={peak} MiB')
            reason = None
            now = time.monotonic()
            if used > LIMIT_MIB:
                reason = f'GPU 0 reached {used} MiB, limit={LIMIT_MIB} MiB'
            elif voice_failed.is_set():
                reason = 'alex-voice health check failed'
            if reason:
                if child is not None:
                    stop_child(child, immediate=True)
                GUARD_LATCH.write_text(reason + '\n')
                log(f'guard tripped: {reason}')
                return
            if child is not None and child.poll() is not None:
                log(f'server exited status={child.returncode}, restarting in 5 seconds')
                child = None
                next_start = now + 5
            if child is None and now >= next_start and used <= 28500:
                child = start_child()
                log(f'server started pid={child.pid}')
            time.sleep(0.1)
    except Exception as error:
        if child is not None:
            stop_child(child, immediate=True)
        GUARD_LATCH.write_text(f'VRAM guard failure: {type(error).__name__}\n')
        raise
    finally:
        if child is not None:
            stop_child(child, immediate=False)
        nvml.nvmlShutdown()


if __name__ == '__main__':
    supervise()
