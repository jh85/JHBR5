#!/usr/bin/env python3
"""FukauraOu MCTS teacher labelling (Stage 1B) using native MultiPV=600 visit counts.

FukauraOu outputs `info ... multipv k score cp X nodes V ... pv M` where:
  - multipv 1 reports total root playouts N_total
  - multipv k >= 2 reports exact child visit count V_k (child.move_count)
So move 1's exact visits = max(1, N_total - sum(V_2..V_m)), giving the EXACT
full root visit distribution of FukauraOu MCTS without modifying FukauraOu!

Supports both relabeling `.rec` shards AND fresh FukauraOu self-play games.
"""
import argparse
import glob
import math
import multiprocessing as mp
import os
import random
import struct
import subprocess
import sys
import time

import cshogi

FLAG_HAS_DIST = 1
FLAG_TEACHER = 2
FLAG_SELFPLAY = 4


def fukauraou_cp_to_jhbr5_cp(cp_fuka, eval_coef=285.0):
    """Convert FukauraOu centipawns (Eval_Coef=285) -> win prob -> JHBR5 WDL-calibrated cp."""
    if cp_fuka >= 29000:
        return 30000
    if cp_fuka <= -29000:
        return -30000
    p = 1.0 / (1.0 + math.exp(-cp_fuka / eval_coef))
    p = min(max(p, 1e-5), 1.0 - 1e-5)
    lo, hi = -12000.0, 12000.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        w = 1.0 / (1.0 + math.exp(-(mid - 270.0) / 340.0))
        l = 1.0 / (1.0 + math.exp(-(-mid - 270.0) / 340.0))
        e = 0.5 * (1.0 + w - l)
        if e < p:
            lo = mid
        else:
            hi = mid
    return max(-30000, min(30000, int(round(0.5 * (lo + hi)))))


class FukauraOuTeacher:
    def __init__(self, engine, cwd, nodes, uct_threads=2, batch_size=128):
        self.nodes = nodes
        self.p = subprocess.Popen(
            [engine], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self.send("usi")
        self.wait("usiok")
        self.send("setoption name EvalDir value .")
        self.send("setoption name USI_OwnBook value false")
        self.send("setoption name ReuseSubtree value false")
        self.send("setoption name MultiPV value 600")
        self.send(f"setoption name NodesLimit value {nodes}")
        self.send(f"setoption name UCT_Threads value {uct_threads}")
        self.send(f"setoption name DNN_Batch_Size value {batch_size}")
        self.send("setoption name PV_Mate_Search_Threads value 0")
        self.send("isready")
        self.wait("readyok")
        self.send("usinewgame")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, tok):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("FukauraOu died")
            if line.strip() == tok:
                return

    def search(self, sfen):
        self.send(f"position sfen {sfen}")
        self.send(f"go nodes {self.nodes}")
        pv = {}  # k -> (cp, nodes, move)
        best = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("FukauraOu died")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "bestmove":
                best = parts[1] if len(parts) > 1 else None
                break
            if parts[0] == "info" and "multipv" in parts and "pv" in parts:
                try:
                    k = int(parts[parts.index("multipv") + 1])
                    si = parts.index("score")
                    if parts[si + 1] == "cp":
                        cp = int(parts[si + 2])
                    elif parts[si + 1] == "mate":
                        cp = 30000 if not parts[si + 2].startswith("-") else -30000
                    else:
                        continue
                    nd = int(parts[parts.index("nodes") + 1]) if "nodes" in parts else 0
                    mv = parts[parts.index("pv") + 1]
                    pv[k] = (cp, nd, mv)
                except (ValueError, IndexError):
                    continue
        if not best or best in ("resign", "win") or 1 not in pv:
            return best, 0, []
        cp1, total_nodes, mv1 = pv[1]
        other_sum = sum(v[1] for k, v in pv.items() if k >= 2 and v[1] > 0)
        v1 = max(1, total_nodes - other_sum)
        dist = [(mv1, v1)]
        for k in sorted(pv):
            if k >= 2 and pv[k][1] > 0:
                dist.append((pv[k][2], pv[k][1]))
        return best, fukauraou_cp_to_jhbr5_cp(cp1), dist

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def iter_shard_records(path, jhbr5, stride=1):
    idx = 0
    with open(path, "rb") as f:
        if f.read(16)[:7] != b"JHBR5RC":
            return
        while True:
            head = f.read(44)
            if len(head) < 44:
                return
            sfen32, _sc, _mv, ply, result, _fl, n_dist, _ = struct.unpack("<32shHHbBHH", head)
            if n_dist:
                f.read(4 * n_dist)
            if idx % stride == 0:
                try:
                    yield jhbr5.sfen_from_packed(sfen32, max(ply, 1)), ply, result
                except RuntimeError:
                    pass
            idx += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/home/ei/Downloads/shogi/FukauraOu/FukauraOu")
    ap.add_argument("--engine-cwd", default="/home/ei/Downloads/shogi/FukauraOu")
    ap.add_argument("--shards", nargs="*", default=[])
    ap.add_argument("--selfplay", type=int, default=0, help="number of FukauraOu self-play games")
    ap.add_argument("--random-plies", type=int, default=8)
    ap.add_argument("--max-ply", type=int, default=260)
    ap.add_argument("--nodes", type=int, default=400)
    ap.add_argument("--uct-threads", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", default="/home/ei/Downloads/shogi/JHBR5/build")
    args = ap.parse_args()

    sys.path.insert(0, args.build)
    import jhbr5
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    eng = FukauraOuTeacher(args.engine, args.engine_cwd, args.nodes, args.uct_threads, args.batch_size)
    w = jhbr5.RecordWriter(args.out)
    t0 = time.time()
    n = 0

    if args.selfplay > 0:
        rng = random.Random(args.seed)
        for g in range(args.selfplay):
            board = cshogi.Board()
            for _ in range(rng.randint(2, args.random_plies)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
            game = []
            outcome = 0
            while True:
                if board.is_game_over():
                    outcome = -1 if board.turn == cshogi.BLACK else 1
                    break
                if board.move_number > args.max_ply or board.is_draw():
                    break
                if board.is_nyugyoku():
                    outcome = 1 if board.turn == cshogi.BLACK else -1
                    break
                sfen = board.sfen()
                best, score, dist = eng.search(sfen)
                if not best or best in ("resign", "win"):
                    outcome = (-1 if board.turn == cshogi.BLACK else 1) if best != "win" else (1 if board.turn == cshogi.BLACK else -1)
                    break
                if abs(score) >= 12000:
                    outcome = (1 if score > 0 else -1) * (1 if board.turn == cshogi.BLACK else -1)
                    game.append((sfen, score, best, board.move_number, board.turn, dist))
                    break
                game.append((sfen, score, best, board.move_number, board.turn, dist))
                board.push_usi(best)
            for sfen, score, best, ply, turn, dist in game:
                r = outcome if turn == cshogi.BLACK else -outcome
                try:
                    w.write(sfen, score, best, ply, r, dist, FLAG_HAS_DIST | FLAG_TEACHER | FLAG_SELFPLAY)
                    n += 1
                except RuntimeError:
                    pass
            if (g + 1) % 10 == 0:
                dt = time.time() - t0
                print(f"selfplay {g + 1}/{args.selfplay} games, {n} pos ({n / dt:.1f} pos/s)", flush=True)
    else:
        shards = []
        for s in args.shards:
            shards += sorted(glob.glob(s)) or [s]
        for shard in shards:
            for sfen, ply, result in iter_shard_records(shard, jhbr5, stride=args.stride):
                best, score, dist = eng.search(sfen)
                if not best or best in ("resign", "win") or not dist:
                    continue
                try:
                    w.write(sfen, score, best, ply, result, dist, FLAG_HAS_DIST | FLAG_TEACHER)
                    n += 1
                except RuntimeError:
                    continue
                if n % 500 == 0:
                    dt = time.time() - t0
                    print(f"labeled {n} pos ({n / dt:.1f} pos/s)", flush=True)
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break

    w.close()
    eng.close()
    print(f"DONE: {n} records in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
