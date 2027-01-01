"""Run from the project root after compiling plate."""
import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def run(**options):
    cmd = [str(Path("plate").resolve())] + [f"{k}={v}" for k, v in options.items()]
    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return {k: float(v) for k, v in next(csv.DictReader(result.stdout.splitlines())).items()}


def validate(path):
    def field(**options):
        info = run(out=path, **options)
        assert info["threads"] == options.get("threads", 1)
        return np.loadtxt(path, delimiter=","), info

    for steps in (17, 18):
        opts = dict(nx=73, ny=49, width=.17, height=.08, left=75, right=9,
                    top=40, bottom=5, steps=steps, source=125, wave=10)
        ref, _ = field(**opts)
        assert np.all(ref[0] == 5) and np.all(ref[-1] == 40)
        assert np.all(ref[1:-1, 0] == 75) and np.all(ref[1:-1, -1] == 9)
        for mode in ("column", "omp", "simd", "blocked"):
            values, _ = field(**opts, mode=mode, tile=13, threads=1 if mode == "column" else 4)
            np.testing.assert_allclose(values, ref, atol=1e-10, rtol=0)
    heated, _ = field(nx=3, ny=3, dt=.001, steps=1, source=100)
    np.testing.assert_allclose(heated[1, 1], 20.1)
    for invalid in (dict(dt=10), dict(nx=2), dict(alpha=-1), dict(metal="unknown")):
        try:
            run(**invalid)
        except subprocess.CalledProcessError as error:
            assert error.returncode == 1
        else:
            raise AssertionError(invalid)

    print("metal,n,steps,time_s,rmse_K,max_error_K,order")
    for metal in ("aluminium", "copper", "steel"):
        previous = None
        for n in (33, 65, 129):
            steps = 64*((n-1)//32)**2
            values, info = field(nx=n, ny=n, steps=steps, wave=50, metal=metal,
                                 mode="simd", threads=2)
            time = steps*info["dt"]
            sine = np.sin(np.linspace(0, np.pi, n))
            exact = 20 + 50*np.outer(sine, sine)*np.exp(-2*np.pi**2*info["alpha"]*time/.1**2)
            error = np.abs(values-exact)
            order = np.log2(previous/error.max()) if previous else None
            assert error.max() < .02 and (order is None or 1.95 < order < 2.05)
            print(f"{metal},{n},{steps},{time:.8g},{np.sqrt(np.mean(error**2)):.8g},"
                  f"{error.max():.8g},{'' if order is None else round(order, 4)}")
            previous = error.max()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        validate(Path(folder)/"field.csv")
