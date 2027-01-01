from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from validate import run

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": "#16324b"})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
fig.suptitle("Plate temperature after 2 seconds", weight="bold", fontsize=16)
with TemporaryDirectory() as folder:
    path = Path(folder)/"plate.csv"
    for ax, metal in zip(axes, ("aluminium", "copper", "steel")):
        run(nx=129, ny=129, steps=2000, dt=.001, source=50, left=70,
            mode="simd", threads=4, metal=metal, out=path)
        data = np.loadtxt(path, delimiter=",")
        image = ax.imshow(data, origin="lower", extent=(0, 100, 0, 100),
                          vmin=20, vmax=100, cmap="inferno")
        ax.set(title=metal.title(), xlabel="x (mm)")
        ax.text(4, 93, f"Center  {data[64,64]:.1f} °C", color="white",
                bbox=dict(facecolor="black", alpha=.55, edgecolor="none"))
axes[0].set_ylabel("y (mm)")
fig.colorbar(image, ax=axes, label="Temperature (°C)", shrink=.8)
fig.savefig("plates.png", dpi=160)

rows = np.genfromtxt("performance.csv", delimiter=",", names=True, encoding="utf8", dtype=None)
fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained", sharey="row")
fig.suptitle("Thread scaling by grid size", weight="bold", fontsize=16)
for col, n in enumerate((256, 512, 1024)):
    axes[0, col].set_title(f"{n} × {n}")
    for i, key in enumerate(("speedup", "efficiency")):
        ax = axes[i, col]
        ax.axhline(1, color="#8796a7", linestyle="--", linewidth=1)
        for mode, color in zip(("omp", "simd", "blocked"), ("#1954a1", "#008578", "#ce5023")):
            group = rows[(rows["n"] == n) & (rows["mode"] == mode)]
            ax.plot(group["threads"], group[key], "o-", color=color, label=mode)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.15)
        if i:
            ax.set_xlabel("Threads")
axes[0, 0].set_ylabel("Speedup vs scalar (×)")
axes[1, 0].set_ylabel("Parallel efficiency")
axes[1, 2].legend(frameon=False)
fig.savefig("scaling.png", dpi=160)
