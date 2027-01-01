# Multithreaded Thermal Simulation Engine

A C++17 finite-difference solver for transient heat conduction in a rectangular
plate. Compare five ways to execute the same stencil, from a sequential
reference to tiled OpenMP with SIMD.

On a 512 × 512 grid, eight-thread SIMD reduced median compute time from
55.7 ms to 19.0 ms for 200 steps, a **2.92× speedup** over the scalar solver.

![Three simulated plates at the same physical time](plates.png)

All three plates start at 20 °C with a 70 °C left edge, three 20 °C edges
and a central heater adding 50 K/s within a 10 mm radius. Steel's lower
diffusivity keeps heat closer to the source. Each image uses the same color
scale and 2,000 steps of 1 ms.

## Build and reproduce

Use GCC with OpenMP (MSYS2 UCRT64 on Windows, including libgomp) and Python 3.
Run in the repository root.

```powershell
g++ -std=c++17 -O3 -march=native -fopenmp -fno-tree-vectorize -fopt-info-vec-optimized main.cpp -o plate.exe
.\plate.exe mode=simd threads=4 metal=copper nx=129 ny=129 steps=2000 dt=.001 left=70 source=50 out=field.csv
python -m pip install -r requirements.txt
python validate.py
python benchmark.py
python plots.py
```

On Linux compile to `plate`, invoke `./plate` and use `python3`. The GCC
flags disable automatic vectorization of the scalar baselines while retaining
explicit OpenMP SIMD. GCC 16.2 reported 32-byte vectors for the stencil on
the test machine. Native binaries target the build CPU.

## Measured scaling

![Speedup and efficiency across three grid sizes](scaling.png)

Windows, AMD Ryzen 9 8945HS, GCC 16.2. Each case ran once to warm up and
three more times in shuffled rounds. Each invocation starts a new process.
The steady-clock timer covers stepping, team startup and barriers, excluding
initialization, peak calculation and file I/O. [Raw trial times](performance.csv)

| Grid | Steps | Fastest median mode | Threads | Speedup vs scalar |
| --- | ---: | --- | ---: | ---: |
| 256 × 256 | 600 | SIMD | 1 | 1.44× |
| 512 × 512 | 200 | SIMD | 8 | 2.92× |
| 1024 × 1024 | 60 | SIMD | 8 | 1.62× |

At 1024 × 1024 the scalar row sweep took 88.5 ms versus 1,946 ms for
column traversal. Adjacent doubles are 8 bytes apart along a row and
8,192 bytes apart down a column. Both traversals use the same storage.
The tiled kernel did not win at these sizes. A 64-row tile gives only
four parallel row bands on the smallest grid, leaving some threads idle.

Speedup = scalar median / case median. Parallel efficiency = same-mode
one-thread median / (thread count × case median), isolating thread scaling
from SIMD gains. MLUPS counts millions of interior updates per second.
Thread affinity and CPU frequency were uncontrolled. Compare times within
a grid since step counts differ. These runs measure this machine only.

## Inputs and output

Pass space-separated key=value arguments. The executable prints elapsed
seconds, time step, diffusivity, peak temperature and actual team size as CSV.

| Keys | Defaults and meaning |
| --- | --- |
| nx, ny | 257 each, including boundaries |
| width, height | 0.1 m each |
| metal | aluminium, copper or steel |
| alpha | illustrative constant diffusivity in m²/s, respectively 9.7e-5, 1.11e-4 or 1.2e-5. Override for a specific alloy |
| initial, wave | 20 °C uniform base plus a sine mode of amplitude 0 K |
| left, right, top, bottom | fixed temperatures, default to initial. Top and bottom own the corners |
| source, radius, cx, cy | 0 K/s inside a 0.01 m disk centered on the plate. Coordinates in metres from bottom left |
| steps, dt | 500 updates, default 90% of the stability limit in seconds |
| mode | scalar (default), column, omp, simd or blocked |
| threads, tile | 1 thread, 64 × 64 nodes per tile. Serial modes require 1 thread |
| out | optional final CSV matrix in °C, bottom row first |

## Numerical method and validation

The solver uses a five-point stencil for the heat equation ∂T/∂t = α∇²T + S, forward Euler
time integration and two row-major buffers. A barrier separates successive
parallel updates. The model assumes constant properties, uniform temperature
through the thickness and fixed edge temperatures. S is a prescribed
temperature rate. Surface convection and radiation are omitted.

The solver rejects time steps above the explicit stability limit.

$$
\Delta t \leq \frac{1}{2\alpha \left(1/\Delta x^2 + 1/\Delta y^2\right)}
$$

For a square of side L with no heater and all edges fixed at 20 °C,
the validation script compares every grid point with the exact solution

$$
T(x,y,t) = 20 + 50 \sin\left(\frac{\pi x}{L}\right)
\sin\left(\frac{\pi y}{L}\right)
\exp\left(-\frac{2\pi^2\alpha t}{L^2}\right).
$$

[Convergence data](validation.csv) show maximum errors of 0.01439,
0.00359 and 0.000897 K for 33, 65 and 129 nodes per axis. Halving spacing
and quartering the time step gives approximately second-order convergence
in spacing. The method remains first order in time. Each metal uses a fixed
final time across refinements. Equal dimensionless times explain the
matching errors across metals.

The validation script also checks unstable input rejection, the heater,
edge values and agreement within 1e-10 K across all five kernels for odd
and even step counts on a rectangular grid with partial tiles.
