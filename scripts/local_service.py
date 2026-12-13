"""Manage one loopback SpeakAI server. Only the local filesystem can request shutdown."""
import argparse
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time


HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}"
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def controller(runtime):
    import msvcrt
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "controller.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("另一个启动或停止操作正在进行，请稍后再试。") from None
        yield


def available():
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind((HOST, PORT))
        except OSError:
            return False
        return True


def identity():
    connection = HTTPConnection(HOST, PORT, timeout=1)
    try:
        connection.request("GET", "/api/local-instance")
        reply = connection.getresponse()
        if reply.status == 200:
            result = json.loads(reply.read(1024))
            if isinstance(result, dict):
                return result.get("instance")
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        connection.close()
    return None


def worker(runtime, token):
    import uvicorn
    from server.main import app

    stop = runtime / (token + ".stop")

    @app.get("/api/local-instance")
    def local_instance():
        return {"instance": token}

    class LocalServer(uvicorn.Server):
        async def on_tick(self, counter):
            return stop.exists() or await super().on_tick(counter)

    try:
        LocalServer(uvicorn.Config(app, host=HOST, port=PORT)).run()
    finally:
        stop.unlink(missing_ok=True)
        (runtime / (token + ".done")).touch()


def manage(action, data):
    runtime = data / "runtime"
    state = runtime / "instance.txt"
    with controller(runtime):
        running = not available()
        token = state.read_text(encoding="ascii").strip() if state.exists() else ""
        if running and (len(token) != 32 or not token.isalnum() or identity() != token):
            raise SystemExit("8765 已被其他服务占用或服务未响应。未停止任何程序，也不会切换端口。")
        if action == "status":
            print("运行中 " + URL if running else "已停止")
            print("数据目录", data)
            return
        if running and action == "start":
            print("已在运行", URL)
            return
        if running:
            done = runtime / (token + ".done")
            (runtime / (token + ".stop")).touch()
            deadline = time.monotonic() + 150
            while not done.exists() or not available():
                if time.monotonic() >= deadline:
                    raise SystemExit("服务尚未完成退出，请检查日志。没有强制结束进程。")
                time.sleep(.2)
            done.unlink()
            state.unlink(missing_ok=True)
        if action == "stop":
            print("已停止")
            return
        token = secrets.token_hex(16)
        state.write_text(token, encoding="ascii")
        env = os.environ.copy()
        for name in ("SPEAKAI_DB_PATH", "SPEAKAI_ASR_MODEL",
                     "SPEAKAI_KOKORO_DIR", "SPEAKAI_PRONUNCIADA_CACHE", "PYTHONPATH"):
            env.pop(name, None)
        env.update(SPEAKAI_LOCAL_DIR=str(data), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
        log = runtime / "server.log"
        with log.open("ab") as output:
            child = subprocess.Popen(
                [sys.executable, "-B", "-s", "-m", "scripts.local_service", "serve", "--token", token],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 40
        while child.poll() is None and time.monotonic() < deadline:
            if identity() == token:
                print("已启动", URL)
                return
            time.sleep(.2)
        if child.poll() is None:
            (runtime / (token + ".stop")).touch()
        raise SystemExit(f"启动未通过检查，请查看 {log}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "stop", "restart", "status", "serve"])
    parser.add_argument("--token", help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = Path(os.environ.get("SPEAKAI_LOCAL_DIR") or ROOT / "local").resolve()
    if args.action == "serve":
        if not args.token or args.token != (data / "runtime/instance.txt").read_text(encoding="ascii"):
            parser.error("请通过统一入口启动")
        worker(data / "runtime", args.token)
    else:
        manage(args.action, data)


if __name__ == "__main__":
    main()
