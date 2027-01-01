"""Collect interleaved trials and report median time for equal work."""
import csv
import random
from statistics import median
from validate import run

cases = [("scalar", 1), ("column", 1)] + [
    (mode, t) for mode in ("omp", "simd", "blocked") for t in (1, 2, 4, 8)]
rng = random.Random(42)
with open("performance.csv", "w", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow("n,steps,mode,threads,trial1_s,trial2_s,trial3_s,median_s,speedup,efficiency,mlups".split(","))
    for n, steps in [(256, 600), (512, 200), (1024, 60)]:
        times = {case: [] for case in cases}
        for repeat in range(4):
            order = cases.copy()
            rng.shuffle(order)
            for mode, t in order:
                info = run(nx=n, ny=n, mode=mode, threads=t, steps=steps, source=100)
                assert info["threads"] == t
                if repeat:
                    times[mode, t].append(info["seconds"])
        for (mode, t), trials in times.items():
            elapsed = median(trials)
            speedup = median(times["scalar", 1])/elapsed
            efficiency = median(times[mode, 1])/elapsed/t
            writer.writerow([n, steps, mode, t, *trials, elapsed, round(speedup, 3),
                             round(efficiency, 4), round((n-2)**2*steps/elapsed/1e6, 2)])
        output.flush()
