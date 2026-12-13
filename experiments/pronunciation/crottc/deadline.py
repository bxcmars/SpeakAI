"""Keep a single warm model in a killable process. No Torch objects cross the pipe."""

import json
import math
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def _serve(pipe, factory, config, mailbox):
    # Send a tiny completion signal *after* serialization. A blocked large recv()
    # after poll() would otherwise escape the deadline, including on Windows.
    def ready(row):
        mailbox.write_text(json.dumps(row, allow_nan=False), encoding="utf-8")
        pipe.send_bytes(b"1")

    metadata, infer = factory(**config)
    ready(metadata)
    while (key := pipe.recv()) is not None:
        try:
            result = infer(key)
        except Exception as error:
            import traceback
            traceback.print_exc()
            result = {"failed": type(error).__name__}
        ready(result)


def supervised(factory, config, keys, scratch, *, startup=150, timeout=30):
    """One startup budget and one deadline per input. Never retry a timed-out clip."""
    if not all(math.isfinite(n) and n > 0 for n in (startup, timeout)):
        raise ValueError("Deadlines must be finite and positive")
    ctx = get_context("spawn")
    remaining = iter(keys)
    key = next(remaining, None)
    while key is not None:
        with TemporaryDirectory(dir=scratch) as directory:
            mailbox = Path(directory) / "result.json"
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_serve, args=(child, factory, config, mailbox))
            begin = perf_counter()
            process.start()
            child.close()

            def receive(seconds):
                try:
                    if seconds <= 0 or not parent.poll(seconds):
                        return None
                    if parent.recv_bytes(1) != b"1":
                        raise RuntimeError("Bad worker response")
                except EOFError as exc:
                    raise RuntimeError("Worker exited before completing a request") from exc
                return json.loads(mailbox.read_text(encoding="utf-8"))

            try:
                meta = receive(startup - (perf_counter() - begin))
                if meta is None:
                    raise TimeoutError("Model startup deadline exceeded")
                meta.update(startup_s=perf_counter() - begin, timeout_s=timeout, startup_limit_s=startup)
                while key is not None:
                    begin = perf_counter()
                    parent.send(key)
                    row = receive(timeout - (perf_counter() - begin))
                    if row is None:
                        process.kill()
                        process.join(3)
                        yield key, dict(failed="Timeout", elapsed_s=perf_counter() - begin, meta=meta)
                        key = next(remaining, None)
                        break
                    row.setdefault("elapsed_s", perf_counter() - begin)
                    yield key, dict(row, meta=meta)
                    meta = None
                    key = next(remaining, None)
                else:
                    parent.send(None)
                    process.join(3)
            finally:
                parent.close()
                if process.is_alive():
                    process.kill()
                    process.join(3)
                process.close()
