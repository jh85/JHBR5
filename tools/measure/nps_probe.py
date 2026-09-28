#!/usr/bin/env python3
"""Engine NPS at fixed nodes for one binary: nps_probe.py <engine> [threads] [opts k=v ...]"""
import subprocess, sys, re, time
BEST = "/workspace/runs/selfplay/nets/best"
eng, threads = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "4")
extra = [a.split("=", 1) for a in sys.argv[3:]]
pos = [l.split("\t")[0].strip() for l in open("/workspace/JHBR5/test/positions.txt") if l.strip()]
pos = [p for p in pos if p.count("k") + p.count("K") >= 2][:12]
e = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                     cwd="/workspace/JHBR5")
w = lambda s: (e.stdin.write(s + "\n"), e.stdin.flush())
w("usi")
while "usiok" not in e.stdout.readline(): pass
for k, v in [("ValueNet", f"{BEST}/value.nn"), ("PolicyNet", f"{BEST}/policy.nn"), ("Threads", threads)] + extra:
    w(f"setoption name {k} value {v}")
w("isready")
while "readyok" not in e.stdout.readline(): pass
tot_n = tot_t = 0.0
for p in pos:
    w("usinewgame"); w(f"position sfen {p}")
    t = time.time(); w("go nodes 200000")
    last = None
    while True:
        l = e.stdout.readline()
        if l.startswith("info") and " nodes " in l: last = l
        if l.startswith("bestmove"): break
    tot_t += time.time() - t
    tot_n += int(re.search(r" nodes (\d+)", last).group(1)) if last else 200000
w("quit"); e.wait()
print(f"{eng} threads={threads} {' '.join(a for a in sys.argv[3:])}: {tot_n/tot_t:,.0f} nps")
