#!/usr/bin/env python3
"""Generate unsettled / off-PV tactical perturbation shards from Suisho .rec shards.

Samples positions from input .rec shards and plays 1-2 plies of plausible
tactical/off-PV moves (mixture of captures, checks, promotions, drops, and
random legal moves) so the teacher labels tactically unstable states that
Monty MCTS encounters during first expansion.

Strictly preserves game-disjointness by operating on separate train/val inputs.
"""
import argparse
import glob
import multiprocessing as mp
import os
import random
import struct
import sys
import time

import cshogi

FLAG_PERTURBED = 32


def iter_sfens(path, jhbr5, stride=1):
    idx = 0
    with open(path, "rb") as f:
        if f.read(16)[:7] != b"JHBR5RC":
            return
        while True:
            head = f.read(44)
            if len(head) < 44:
                return
            sfen32, _score, _mv, ply, _res, _flags, n_dist, _ = struct.unpack("<32shHHbBHH", head)
            if n_dist:
                f.read(4 * n_dist)
            if idx % stride == 0:
                try:
                    yield jhbr5.sfen_from_packed(sfen32, max(ply, 1)), ply
                except RuntimeError:
                    pass
            idx += 1


def pick_perturbation_move(board, rng, tactical_prob=0.65):
    moves = list(board.legal_moves)
    if not moves:
        return None
    if rng.random() < tactical_prob:
        tactical = [m for m in moves if cshogi.move_cap(m) != 0 or cshogi.move_is_drop(m) or cshogi.move_is_promotion(m)]
        if tactical:
            return rng.choice(tactical)
    return rng.choice(moves)


def worker(job):
    wid, shards, out_path, per_worker_limit, stride, seed, build = job
    sys.path.insert(0, build)
    import jhbr5
    rng = random.Random(seed + wid * 9973)
    w = jhbr5.RecordWriter(out_path)
    board = cshogi.Board()
    written = 0
    for shard in shards:
        for sfen, ply in iter_sfens(shard, jhbr5, stride=stride):
            board.set_sfen(sfen)
            plies = rng.choice([1, 2])
            ok = True
            for _ in range(plies):
                m = pick_perturbation_move(board, rng)
                if m is None:
                    ok = False
                    break
                board.push(m)
                if board.is_game_over() or board.is_nyugyoku():
                    ok = False
                    break
            if not ok:
                continue
            try:
                w.write(board.sfen(), 0, "", ply + plies, 0, [], FLAG_PERTURBED)
                written += 1
            except RuntimeError:
                continue
            if per_worker_limit and written >= per_worker_limit:
                w.close()
                return wid, written
    w.close()
    return wid, written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output prefix -> <out>.partK.rec")
    ap.add_argument("--total", type=int, default=5000000)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--build", default="/home/ei/Downloads/shogi/JHBR5/build")
    args = ap.parse_args()

    shards = []
    for s in args.shards:
        shards += sorted(glob.glob(s)) or [s]
    assert shards, "no input shards"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    random.Random(args.seed).shuffle(shards)
    nw = min(args.workers, len(shards))
    per = (args.total + nw - 1) // nw
    jobs = [(i, shards[i::nw], f"{args.out}.part{i:02d}.rec", per, args.stride, args.seed, args.build)
            for i in range(nw)]
    t0 = time.time()
    tot = 0
    with mp.Pool(nw) as pool:
        for wid, n in pool.imap_unordered(worker, jobs):
            tot += n
            print(f"worker {wid}: {n:,} perturbed positions", flush=True)
    print(f"done: {tot:,} perturbed positions in {time.time() - t0:.1f}s -> {args.out}.part*.rec")


if __name__ == "__main__":
    main()
