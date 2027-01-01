#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;

struct Options {
    map<string, string> args;
    string take(string key, string fallback) {
        auto node = args.extract(key);
        return node.empty() ? fallback : node.mapped();
    }
    double number(string key, double fallback) {
        auto s = take(key, "");
        if (s.empty()) return fallback;
        size_t used;
        double v = stod(s, &used);
        if (used != s.size() || !isfinite(v)) throw invalid_argument(key);
        return v;
    }
    int count(string key, int fallback, int minimum, int maximum) {
        double v = number(key, fallback);
        if (v < minimum || v > maximum || floor(v) != v) throw invalid_argument(key);
        return int(v);
    }
};

int main(int argc, char** argv) try {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        string s = argv[i];
        auto p = s.find('=');
        if (p == string::npos || !p || p+1 == s.size() ||
            !opt.args.emplace(s.substr(0,p), s.substr(p+1)).second)
            throw invalid_argument("Expected unique key=value: " + s);
    }
    int nx = opt.count("nx", 257, 3, 8192), ny = opt.count("ny", 257, 3, 8192);
    int steps = opt.count("steps", 500, 1, 100000000);
    double width = opt.number("width", .1), height = opt.number("height", .1);
    string metal = opt.take("metal", "aluminium");
    const map<string,double> diffusivity{{"aluminium", 9.7e-5}, {"copper", 1.11e-4}, {"steel", 1.2e-5}};
    if (!diffusivity.count(metal)) throw invalid_argument("Unknown metal");
    double alpha = opt.number("alpha", diffusivity.at(metal));
    if (width <= 0 || height <= 0 || alpha <= 0) throw invalid_argument("Nonpositive physical parameter");
    double dx = width/(nx-1), dy = height/(ny-1);
    double limit = .5 / (alpha * (1/(dx*dx) + 1/(dy*dy)));
    double dt = opt.number("dt", .9*limit);
    if (!isfinite(limit) || dt <= 0 || dt > limit) throw invalid_argument("Unstable or invalid dt");
    double rx = alpha*dt/(dx*dx), ry = alpha*dt/(dy*dy);
    double base = opt.number("initial", 20), left = opt.number("left", base);
    double right = opt.number("right", base), top = opt.number("top", base);
    double bottom = opt.number("bottom", base), wave = opt.number("wave", 0);
    double power = opt.number("source", 0), radius = opt.number("radius", .01);
    double cx = opt.number("cx", width/2), cy = opt.number("cy", height/2);
    if (radius < 0) throw invalid_argument("Negative radius");
    string out = opt.take("out", "");
    string mode = opt.take("mode", "scalar");
    int threads = opt.count("threads", 1, 1, 256);
    int tile = opt.count("tile", 64, 1, 8192);
    if (mode != "scalar" && mode != "column" && mode != "omp" &&
        mode != "simd" && mode != "blocked") throw invalid_argument("Unknown mode");
    if ((mode == "column" || mode == "scalar") && threads != 1)
        throw invalid_argument("Serial modes require one thread");
    omp_set_dynamic(0);
    if (!opt.args.empty()) throw invalid_argument("Unknown option: " + opt.args.begin()->first);

    vector<double> a(nx*ny), heat(nx*ny);
    const double pi = acos(-1.);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int k = y*nx+x;
            a[k] = y == 0 ? bottom : y == ny-1 ? top : x == 0 ? left : x == nx-1 ? right :
                base + wave*sin(pi*x/(nx-1))*sin(pi*y/(ny-1));
            if (hypot(x*dx-cx, y*dy-cy) <= radius) heat[k] = dt*power;
        }
    }
    auto b = a;
    int actual = 1;
    auto start = chrono::steady_clock::now();
    if (mode == "scalar" || mode == "column") {
        // Identical arithmetic, two traversal orders on the same row-major field.
        int outer = mode == "column" ? nx : ny;
        int inner = mode == "column" ? ny : nx;
        int stride = mode == "column" ? nx : 1;
        for (int t = 0; t < steps; ++t) {
            for (int i = 1; i < outer-1; ++i) {
                for (int j = 1; j < inner-1; ++j) {
                    int k = i*(stride == 1 ? nx : 1) + j*stride;
                    b[k] = a[k] + rx*(a[k-1]+a[k+1]-2*a[k])
                         + ry*(a[k-nx]+a[k+nx]-2*a[k]) + heat[k];
                }
            }
            a.swap(b);
        }
    } else {
        const bool tiled = mode == "blocked", vectorized = mode != "omp";
        int chunk = tiled ? tile : 1;
        int span = tiled ? tile : nx;
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            actual = omp_get_num_threads();
            // Alternate buffers by parity. Each worksharing barrier completes one step.
            for (int t = 0; t < steps; ++t) {
                const double* src = (t%2 ? b : a).data();
                double* dst = (t%2 ? a : b).data();
                #pragma omp for schedule(static)
                for (int y0 = 1; y0 < ny-1; y0 += chunk) {
                    for (int x0 = 1; x0 < nx-1; x0 += span) {
                        int end = min(nx-1, x0+span);
                        for (int y = y0; y < min(y0+chunk, ny-1); ++y) {
                            #pragma omp simd if(vectorized)
                            for (int x = x0; x < end; ++x) {
                                int k = y*nx+x;
                                dst[k] = src[k] + rx*(src[k-1]+src[k+1]-2*src[k])
                                       + ry*(src[k-nx]+src[k+nx]-2*src[k]) + heat[k];
                            }
                        }
                    }
                }
            }
        }
        if (steps%2) a.swap(b);
    }
    double elapsed = chrono::duration<double>(chrono::steady_clock::now()-start).count();
    cout << setprecision(16) << "seconds,dt,alpha,peak,threads\n" << elapsed << ',' << dt
         << ',' << alpha << ',' << *max_element(a.begin(),a.end()) << ',' << actual << '\n';
    if (!out.empty()) {
        ofstream file;
        file.exceptions(ios::failbit | ios::badbit);
        file.open(out);
        file << setprecision(17);
        for (int k = 0; k < nx*ny; ++k) file << a[k] << ((k+1)%nx ? ',' : '\n');
        file.close();
    }
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
