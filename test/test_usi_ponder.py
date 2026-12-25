#!/usr/bin/env python3
"""USI ponder protocol tests for JHBR5."""

import queue
import subprocess
import sys
import threading
import time


class UsiProc:
    def __init__(self, binary: str, value_net: str, policy_net: str):
        self.proc = subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.q: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()
        self.value_net = value_net
        self.policy_net = policy_net

    def _read_loop(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\r\n"))
        self.q.put(None)

    def send(self, cmd: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix: str, timeout: float = 10.0) -> list[str]:
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for {prefix!r}; got {lines[-10:]}")
            try:
                ln = self.q.get(timeout=rem)
            except queue.Empty:
                raise TimeoutError(f"Timed out waiting for {prefix!r}; got {lines[-10:]}")
            if ln is None:
                raise RuntimeError(f"Engine exited before {prefix!r}; got {lines[-10:]}")
            lines.append(ln)
            if ln.startswith(prefix):
                return lines

    def assert_no_bestmove_for(self, duration: float):
        deadline = time.monotonic() + duration
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return
            try:
                ln = self.q.get(timeout=rem)
            except queue.Empty:
                return
            if ln is None:
                raise RuntimeError("Engine exited unexpectedly while pondering")
            if ln.startswith("bestmove"):
                raise AssertionError(f"Premature bestmove while pondering: {ln!r}")

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=5.0)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5.0)


def run_tests(binary: str, value_net: str, policy_net: str):
    eng = UsiProc(binary, value_net, policy_net)
    try:
        # 1. Option exposure & handshake
        eng.send("usi")
        usi_lines = eng.read_until("usiok")
        assert any("option name USI_Ponder type check default false" in l for l in usi_lines), \
            "Missing USI_Ponder option in usi output"
        eng.send(f"setoption name ValueNet value {value_net}")
        eng.send(f"setoption name PolicyNet value {policy_net}")
        eng.send("setoption name Threads value 2")
        eng.send("setoption name EvalCacheMB value 8")
        eng.send("setoption name TreeMemoryMB value 512")
        eng.send("setoption name TimeManagement value on")
        eng.send("setoption name MoveOverheadMs value 30")
        eng.send("setoption name USI_Ponder value true")
        eng.send("isready")
        eng.read_until("readyok")
        eng.send("usinewgame")

        # 2. go ponder -> ponderhit preserves ponder visits & emits bestmove M ponder P
        eng.send("position startpos")
        eng.send("go ponder byoyomi 250")
        eng.assert_no_bestmove_for(0.35)
        t_hit = time.monotonic()
        eng.send("ponderhit")
        out = eng.read_until("bestmove", timeout=5.0)
        dt_ms = (time.monotonic() - t_hit) * 1000.0
        bm_line = out[-1]
        parts = bm_line.split()
        assert len(parts) >= 4 and parts[2] == "ponder", f"Expected 'bestmove M ponder P', got {bm_line!r}"
        assert 100.0 <= dt_ms <= 1200.0, f"Unexpected post-ponderhit elapsed: {dt_ms:.1f}ms"
        info_lines = [l for l in out if l.startswith("info depth")]
        assert info_lines, "Expected final info line"
        print(f"  OK  go ponder -> ponderhit ({bm_line}, post_hit={dt_ms:.0f}ms)")

        # 3. go ponder -> stop exits promptly and next normal go works cleanly
        eng.send("position startpos moves 2g2f")
        eng.send("go ponder byoyomi 5000")
        eng.assert_no_bestmove_for(0.15)
        t_stop = time.monotonic()
        eng.send("stop")
        out = eng.read_until("bestmove", timeout=3.0)
        stop_ms = (time.monotonic() - t_stop) * 1000.0
        assert stop_ms < 1000.0, f"stop during ponder took too long: {stop_ms:.1f}ms"
        eng.send("position startpos moves 2g2f 8c8d")
        eng.send("go nodes 200")
        out2 = eng.read_until("bestmove", timeout=5.0)
        assert out2[-1].startswith("bestmove "), f"Normal go after ponder stop failed: {out2[-1]!r}"
        print(f"  OK  go ponder -> stop ({stop_ms:.0f}ms) + normal follow-up go")

        # 4. go ponder hitting MaxNodes BEFORE ponderhit must NOT emit bestmove early
        eng.send("setoption name MaxNodes value 100")
        eng.send("isready")
        eng.read_until("readyok")
        eng.send("usinewgame")
        eng.send("position startpos")
        eng.send("go ponder byoyomi 5000")
        eng.assert_no_bestmove_for(0.30)
        t_hit = time.monotonic()
        eng.send("ponderhit")
        out = eng.read_until("bestmove", timeout=3.0)
        dt_ms = (time.monotonic() - t_hit) * 1000.0
        assert dt_ms < 500.0, f"Expected immediate bestmove after finished ponder + ponderhit, got {dt_ms:.1f}ms"
        print(f"  OK  go ponder hitting MaxNodes waits for ponderhit ({dt_ms:.0f}ms)")

        # 5. go ponder proving root mate BEFORE stop must NOT emit bestmove early
        eng.send("setoption name MaxNodes value 100000000")
        eng.send("isready")
        eng.read_until("readyok")
        eng.send("usinewgame")
        eng.send("position sfen 4k4/9/4G4/9/9/9/9/9/8K b G 1")
        eng.send("go ponder byoyomi 5000")
        eng.assert_no_bestmove_for(0.30)
        t_stop = time.monotonic()
        eng.send("stop")
        out = eng.read_until("bestmove", timeout=3.0)
        dt_ms = (time.monotonic() - t_stop) * 1000.0
        assert out[-1].split()[1] == "G*5b", f"Expected mate move G*5b, got {out[-1]!r}"
        assert dt_ms < 500.0, f"Expected immediate mate bestmove after stop, got {dt_ms:.1f}ms"
        print(f"  OK  go ponder proving root mate waits for stop ({out[-1]}, {dt_ms:.0f}ms)")

        # 6. Threads=16 rapid stress test (go ponder / ponderhit / stop / isready / usinewgame)
        eng.send("setoption name Threads value 16")
        eng.send("isready")
        eng.read_until("readyok")
        for i in range(10):
            eng.send("usinewgame")
            eng.send("position startpos")
            if i % 3 == 0:
                eng.send("go ponder byoyomi 150")
                time.sleep(0.02)
                eng.send("stop")
                eng.read_until("bestmove", timeout=5.0)
            elif i % 3 == 1:
                eng.send("go ponder byoyomi 150")
                time.sleep(0.03)
                eng.send("ponderhit")
                eng.read_until("bestmove", timeout=5.0)
            else:
                # Immediate stop race (0ms sleep after go ponder)
                eng.send("go ponder byoyomi 500")
                eng.send("stop")
                eng.read_until("bestmove", timeout=5.0)
            eng.send("isready")
            eng.read_until("readyok", timeout=5.0)
        print("  OK  16-thread rapid ponder/ponderhit/stop/isready stress test (10 cycles)")
    finally:
        eng.close()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <jhbr5> <value.nn> <policy.nn>", file=sys.stderr)
        sys.exit(2)
    run_tests(sys.argv[1], sys.argv[2], sys.argv[3])
    print("=== USI ponder tests passed ===")
