#!/usr/bin/env python3
"""Sample CPU and GPU use while a training process runs; summarize afterwards.

  sample_usage.py record OUT_DIR [--interval 2] [--match isaacgymenvs/train.py]
  sample_usage.py summary OUT_DIR [--skip 60]

`record` runs until killed and writes, every interval:
  usage-gpu.csv     nvidia-smi: utilization, SM clock, power draw and limit, memory
  usage-cpu.csv     whole-machine busy %, busy cores (sum of per-core busy / 100), per-core busy %
  usage-threads.csv the matched process tree's threads: cpu % of one core each (top 12)
Also writes cpu-info.txt (core count, model, cgroup CPU quota).

`summary` prints medians after the first --skip seconds (startup excluded).
Linux only (reads /proc). Python 3.8, stdlib only.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time

GPU_FIELDS = ["utilization.gpu", "utilization.memory", "clocks.sm", "clocks.max.sm",
              "power.draw", "power.limit", "memory.used", "pstate"]
HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def read_cores():
    """Per-core (busy, total) jiffies from /proc/stat."""
    out = []
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                v = [int(x) for x in line.split()[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                out.append((sum(v) - idle, sum(v)))
    return out


def find_pids(match):
    pids = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % p, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if match in cmd and "sample_usage.py" not in cmd:
            pids.append(p)
    return pids


def read_threads(pids):
    """{(pid, tid): (name, utime+stime jiffies)}"""
    out = {}
    for pid in pids:
        try:
            tids = os.listdir("/proc/%s/task" % pid)
        except OSError:
            continue
        for tid in tids:
            try:
                with open("/proc/%s/task/%s/stat" % (pid, tid)) as f:
                    s = f.read()
            except OSError:
                continue
            name = s[s.index("(") + 1:s.rindex(")")]
            rest = s[s.rindex(")") + 2:].split()
            out[(pid, tid)] = (name, int(rest[11]) + int(rest[12]))
    return out


def gpu_sample():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                            "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        return [x.strip() for x in r.stdout.decode().splitlines()[0].split(",")]
    except Exception:
        return [""] * len(GPU_FIELDS)


def cpu_info(out_dir):
    lines = ["cores_visible %d" % len(read_cores()), "os_cpu_count %s" % os.cpu_count()]
    try:
        lines.append("sched_affinity %d" % len(os.sched_getaffinity(0)))
    except Exception:
        pass
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                 "/sys/fs/cgroup/cpu/cpu.cfs_period_us"):
        try:
            with open(path) as f:
                lines.append("%s %s" % (path, f.read().strip()))
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    lines.append(line.strip())
                    break
    except OSError:
        pass
    with open(os.path.join(out_dir, "cpu-info.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def record(a):
    os.makedirs(a.out_dir, exist_ok=True)
    cpu_info(a.out_dir)
    fg = open(os.path.join(a.out_dir, "usage-gpu.csv"), "w", newline="")
    fc = open(os.path.join(a.out_dir, "usage-cpu.csv"), "w", newline="")
    ft = open(os.path.join(a.out_dir, "usage-threads.csv"), "w", newline="")
    wg, wc, wt = csv.writer(fg), csv.writer(fc), csv.writer(ft)
    ncores = len(read_cores())
    wg.writerow(["t"] + GPU_FIELDS)
    wc.writerow(["t", "busy_pct", "busy_cores"] + ["core%d" % i for i in range(ncores)])
    wt.writerow(["t", "pid", "tid", "name", "cpu_pct"])
    t0 = time.time()
    prev_c, prev_t, prev_time = read_cores(), {}, time.time()
    while True:
        time.sleep(a.interval)
        now = time.time()
        t = round(now - t0, 1)
        cores = read_cores()
        per = [100.0 * (b1 - b0) / max(1, (n1 - n0)) for (b1, n1), (b0, n0) in zip(cores, prev_c)]
        busy = sum(b1 - b0 for (b1, _), (b0, _) in zip(cores, prev_c))
        total = sum(n1 - n0 for (_, n1), (_, n0) in zip(cores, prev_c))
        wc.writerow([t, round(100.0 * busy / max(1, total), 1), round(sum(per) / 100, 2)]
                    + [round(x) for x in per])
        prev_c = cores
        threads = read_threads(find_pids(a.match))
        dt = now - prev_time
        rows = []
        for k, (name, j) in threads.items():
            if k in prev_t:
                rows.append((100.0 * (j - prev_t[k][1]) / HZ / dt, k, name))
        for pct, (pid, tid), name in sorted(rows, reverse=True)[:12]:
            wt.writerow([t, pid, tid, name, round(pct, 1)])
        prev_t, prev_time = threads, now
        wg.writerow([t] + gpu_sample())
        for f in (fg, fc, ft):
            f.flush()


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def summary(a):
    d = a.out_dir
    with open(os.path.join(d, "usage-gpu.csv")) as f:
        g = [r for r in csv.DictReader(f) if float(r["t"]) >= a.skip]
    with open(os.path.join(d, "usage-cpu.csv")) as f:
        c = [r for r in csv.DictReader(f) if float(r["t"]) >= a.skip]
    with open(os.path.join(d, "usage-threads.csv")) as f:
        th = [r for r in csv.DictReader(f) if float(r["t"]) >= a.skip]
    out = []
    if g:
        out.append("GPU (median over %d samples)" % len(g))
        for k in GPU_FIELDS[:-1]:
            out.append("  %-20s %s" % (k, med([num(r[k]) for r in g])))
        p, lim = med([num(r["power.draw"]) for r in g]), med([num(r["power.limit"]) for r in g])
        out.append("  power / limit        %.0f%%" % (100 * p / lim if lim else float("nan")))
    if c:
        cores = [k for k in c[0] if k.startswith("core")]
        out.append("CPU (median over %d samples, %d cores visible)" % (len(c), len(cores)))
        out.append("  machine busy %%      %s" % med([num(r["busy_pct"]) for r in c]))
        out.append("  busy cores          %s" % med([num(r["busy_cores"]) for r in c]))
        top = sorted((med([num(r[k]) for r in c]), k) for k in cores)[::-1][:6]
        out.append("  busiest cores       " + ", ".join("%s %.0f%%" % (k, v) for v, k in top))
    if th:
        by = {}
        for r in th:
            by.setdefault((r["tid"], r["name"]), []).append(float(r["cpu_pct"]))
        n = len({r["t"] for r in th})
        top = sorted(((sum(v) / n, k) for k, v in by.items()), reverse=True)[:8]
        out.append("Threads of the training process (mean % of one core)")
        for v, (tid, name) in top:
            out.append("  %-18s tid %-7s %5.1f%%" % (name, tid, v))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(d, "usage-summary.txt"), "w") as f:
        f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out_dir")
    r.add_argument("--interval", type=float, default=2.0)
    r.add_argument("--match", default="isaacgymenvs/train.py")
    s = sub.add_parser("summary")
    s.add_argument("out_dir")
    s.add_argument("--skip", type=float, default=60.0)
    a = ap.parse_args()
    record(a) if a.cmd == "record" else summary(a)


if __name__ == "__main__":
    sys.exit(main())
