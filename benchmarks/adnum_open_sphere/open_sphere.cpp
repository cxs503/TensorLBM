// ADNUM R33b. Constant-reference-density D3Q19 TRT with an interpolated sphere.
// Populations stored as deviations from the resting state. All lengths in cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace open_sphere {
constexpr double pi = 3.14159265358979323846;
constexpr int cx[] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr int cy[] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
constexpr int cz[] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr double w(int q) { return !q ? 1. / 3 : q < 7 ? 1. / 18 : 1. / 36; }
constexpr int opp(int q) { return q % 2 ? q + 1 : q - 1; }
struct Jet {
    double v, t;
    Jet(double a = 0, double b = 0) : v(a), t(b) {}
    Jet operator-() const { return {-v, -t}; }
};
inline Jet operator+(Jet a, Jet b) { return {a.v + b.v, a.t + b.t}; }
inline Jet operator-(Jet a, Jet b) { return {a.v - b.v, a.t - b.t}; }
inline Jet operator*(Jet a, Jet b) { return {a.v * b.v, a.t * b.v + a.v * b.t}; }
inline Jet operator/(Jet a, Jet b) { return {a.v / b.v, (a.t - a.v / b.v * b.t) / b.v}; }
inline Jet root(Jet a) {
    double s = std::sqrt(a.v);
    return {s, a.t / (2 * s)};
}
inline double root(double a) { return std::sqrt(a); }
inline double val(double a) { return a; }
inline double val(Jet a) { return a.v; }
inline double der(double) { return 0; }
inline double der(Jet a) { return a.t; }
struct Halo {
    int q, b, k, s;
};
struct Grid {
    int nx, m, p, stride, n, center;
    int jump[19];
    std::vector<Halo> sides;
    Grid(int d, int upstream, int downstream, int width)
        : nx(d * (upstream + downstream)), m(d * width / 2), p(nx + 2), stride(p * (m + 2)),
          n(stride * (m + 2)), center(d * upstream) {
        for (int q = 0; q < 19; q++)
            jump[q] = cx[q] + cy[q] * p + cz[q] * stride;
        // Every z reflection must see this step's y ghost, also on yz links.
        for (int axis : {1, 2}) {
            for (int q = 0; q < 19; q++) {
                int s = axis == 1 ? cy[q] : cz[q];
                if (!s)
                    continue;
                int b = 0;
                while (b < 19 && (cx[b] != cx[q] || cy[b] != (axis == 1 ? -cy[q] : cy[q]) ||
                                  cz[b] != (axis == 2 ? -cz[q] : cz[q])))
                    b++;
                if (b == 19)
                    throw std::logic_error("specular reflection");
                sides.push_back({q, b, s > 0 ? 0 : m + 1, s > 0 ? 1 : m});
            }
        }
    }
    int at(int i, int j, int k) const { return i + p * j + stride * k; }
};
template <class T> struct Domain : Grid {
    using State = std::array<std::vector<T>, 19>;
    struct Sample {
        int index, dir;
    };
    struct Link {
        int i, q;
        T h;
        Sample near, far, reverse;
    };
    Sample mirror(int i, int j, int k, int dir) const {
        int y = cy[dir], z = cz[dir];
        if (j < 1) {
            j = 1 - j;
            y = -y;
        }
        if (k < 1) {
            k = 1 - k;
            z = -z;
        }
        for (int t = 1; t < 19; t++)
            if (cx[t] == cx[dir] && cy[t] == y && cz[t] == z)
                return {at(i, j, k), t};
        throw std::logic_error("mirror");
    }
    T get(Sample v) const { return a[v.dir][v.index]; }
    State a, b;
    T omega, r;
#ifdef ADNUM_TRT_16
    // Research ablations. Default builds retain the original odd rate of one.
    static_assert(ADNUM_TRT_16 == 0 || ADNUM_TRT_16 == 2 || ADNUM_TRT_16 == 3,
                  "ADNUM_TRT_16 must be 0 (BGK), 2 or 3");
    T odd_rate;
#endif
    double u;
    std::vector<Link> wall;
    std::vector<int> solid;
    int low = 0;
    double gap = 1;
    Domain(int d, int up, int down, int width, double speed, T viscosity, T radius,
           bool build_sphere = true)
        : Grid(d, up, down, width), omega(1 / (.5 + 3 * viscosity)), r(radius), u(speed) {
#ifdef ADNUM_TRT_16
        if constexpr (ADNUM_TRT_16 == 0)
            odd_rate = omega;
        else
            odd_rate = 1 / (.5 + (ADNUM_TRT_16 / 16.) / (3 * viscosity));
#endif
        for (int q = 0; q < 19; q++) {
            double s = 3 * cx[q] * u;
            a[q].assign(n, w(q) * (s + .5 * s * s - 1.5 * u * u));
            b[q].resize(n);
        }
        if (!build_sphere)
            return;
        for (int k = 1; k <= m; k++)
            for (int j = 1; j <= m; j++)
                for (int i = 1; i <= nx; i++) {
                    double X = i - .5 - center, Y = j - .5, Z = k - .5;
                    int h = at(i, j, k);
                    T f = X * X + Y * Y + Z * Z - r * r;
                    if (val(f) <= 0) {
                        solid.push_back(h);
                        continue;
                    }
                    if (val(f) > 4 * val(r) + 5)
                        continue;
                    for (int q = 1; q < 19; q++) {
                        double t = X * cx[q] + Y * cy[q] + Z * cz[q], c = q < 7 ? 1 : 2;
                        if (val(f) + 2 * t + c > 0)
                            continue;
                        T s = 2 * (-t - root(t * t - c * f)) / c;
                        if (!(val(s) > 0 && val(s) <= 2))
                            throw std::logic_error("wall link");
                        auto behind = [&](int n, int dir) {
                            return mirror(i - n * cx[q], j - n * cy[q], k - n * cz[q], dir);
                        };
                        wall.push_back({h, q, s, behind(1, q), behind(2, q), behind(1, opp(q))});
                        low += val(s) < 1;
                        gap = std::min(gap, std::abs(val(s) - 1));
                    }
                }
    }
    // Prescribed incoming kinetic populations upstream; extrapolate the
    // outgoing-plane state into the downstream ghost with density reset to 0.
    void halo() {
        for (int k = 1; k <= m; k++)
            for (int j = 1; j <= m; j++) {
                int i = at(nx, j, k);
                T rho = 0;
                for (int q = 0; q < 19; q++)
                    rho = rho + a[q][i];
                for (int q : {2, 8, 10, 12, 14})
                    a[q][i + 1] = a[q][i] - w(q) * rho;
                for (int q : {1, 7, 9, 11, 13})
                    a[q][i - nx] = w(q) * (3 * u + 3 * u * u);
            }
        // y-ghosts first, then z including yz corners.
        for (auto [q, bq, k, s] : sides) {
            bool y = cy[q] != cy[bq];
            for (int j = y ? 1 : 0; j <= (y ? m : m + 1); j++) {
                int t = y ? at(0, k, j) : at(0, j, k), src = y ? at(0, s, j) : at(0, j, s);
                std::copy_n(a[bq].data() + src, p, a[q].data() + t);
            }
        }
    }
#if defined(ADNUM_RETURN)
    // Opt-in research controls for a stationary wall. h = twice the cut fraction.
    static_assert(ADNUM_RETURN == 1 || ADNUM_RETURN == 2, "ADNUM_RETURN must be 1 or 2");
    static T smooth_return(T h, T sent, T near, T far, T rev, T reverse) {
        if constexpr (ADNUM_RETURN == 1) {
            // Lagrange interpolation at h-1 on (-1,0,h).
            return sent + (1 - h) / (1 + h) * (near - rev);
        } else {
            // Do not evaluate the rational branch near zero.
            if (val(h) >= 1.25)
                return 2 * sent / (h * (1 + h)) + 2 * (h - 1) * rev / h -
                       (h - 1) * reverse / (h + 1);
            T left = .5 * h * (1 + h) * sent + (1 - h * h) * near - .5 * h * (1 - h) * far;
            if (val(h) <= .75)
                return left;
            T right = 2 * sent / (h * (1 + h)) + 2 * (h - 1) * rev / h -
                      (h - 1) * reverse / (h + 1);
            T t = 2 * (h - .75);
            return left + t * t * (3 - 2 * t) * (right - left);
        }
    }
#endif
    T boundary(bool quad) {
        for (auto &f : a)
            for (int i : solid)
                f[i] = 0;
        halo();
        T force = 0;
        for (auto [i, q, h, near, far, reverse] : wall) {
            int o = opp(q), step = jump[q];
            T sent = a[q][i];
            T back;
            if (quad) {
#if defined(ADNUM_RETURN)
                back = smooth_return(h, sent, get(near), get(far), a[o][i], get(reverse));
#else
                back = val(h) < 1 ? .5 * h * (1 + h) * sent + (1 - h * h) * get(near) -
                                        .5 * h * (1 - h) * get(far)
                                  : 2 * sent / (h * (1 + h)) + 2 * (h - 1) * a[o][i] / h -
                                        (h - 1) * get(reverse) / (h + 1);
#endif
            } else {
                back = val(h) < 1 ? h * sent + (1 - h) * get(near) : (sent + (h - 1) * a[o][i]) / h;
            }
            a[o][i + step] = back;
            force = force + cx[q] * (sent + back);
        }
        return 4 * force;
    }
    // Opposite pairs. Odd relaxation = 1, even relaxation = 1/(1/2 + 3 nu).
    template <int q> inline void pair(int i, T even, T base, T xu, T yu, T zu) {
        T s = 3 * (cx[q] * xu + cy[q] * yu + cz[q] * zu);
        T eq = (1 - omega) * even * .5 + omega * w(q) * (base + .5 * s * s);
#ifdef ADNUM_TRT_16
        T old_odd = .5 * (a[q][i - jump[q]] - a[q + 1][i + jump[q]]);
        T odd = (1 - odd_rate) * old_odd + odd_rate * w(q) * s;
        b[q][i] = eq + odd;
        b[q + 1][i] = eq - odd;
#else
        b[q][i] = eq + w(q) * s;
        b[q + 1][i] = eq - w(q) * s;
#endif
    }
    template <int... j> inline void cell(int i, std::integer_sequence<int, j...>) {
        T f[] = {a[2 * j + 1][i - jump[2 * j + 1]]...};
        T g[] = {a[2 * j + 2][i + jump[2 * j + 1]]...};
        T even[] = {(f[j] + g[j])...}, odd[] = {(f[j] - g[j])...};
        T x = odd[0] + odd[3] + odd[4] + odd[5] + odd[6];
        T y = odd[1] + odd[3] - odd[4] + odd[7] + odd[8];
        T z = odd[2] + odd[5] - odd[6] + odd[7] - odd[8];
        T base = a[0][i] + (even[j] + ...) - 1.5 * (x * x + y * y + z * z);
        b[0][i] = (1 - omega) * a[0][i] + (omega / 3) * base;
        (pair<2 * j + 1>(i, even[j], base, x, y, z), ...);
    }
    T advance(bool quad) {
        T F = boundary(quad);
#ifdef ADNUM_PARALLEL
#ifndef _OPENMP
#error "ADNUM_PARALLEL needs -fopenmp"
#endif
        // Boundary and force accumulation stay ordered. Pull streams have one writer per cell.
#pragma omp parallel for schedule(static)
#endif
        for (int k = 1; k <= m; k++)
            for (int j = 1; j <= m; j++) {
                int begin = at(1, j, k);
#pragma omp simd
                for (int i = begin; i < begin + nx; i++)
                    cell(i, std::make_integer_sequence<int, 9>{});
            }
        a.swap(b);
        return F;
    }
    std::array<T, 4> moments(int i) const {
        T d = 0, x = 0, y = 0, z = 0;
        for (int q = 0; q < 19; q++) {
            T f = a[q][i];
            d = d + f;
            x = x + cx[q] * f;
            y = y + cy[q] * f;
            z = z + cz[q] * f;
        }
        return {d, x, y, z};
    }
    double wake() const {
        double last = 0;
        bool reversed = false;
        for (int i = center + int(val(r)) + 1; i <= nx; i++) {
            double x = i - .5 - center;
            if (x <= val(r))
                continue;
            double ux = 1.25 * val(moments(at(i, 1, 1))[1]) -
                        .125 * (val(moments(at(i, 1, 2))[1]) + val(moments(at(i, 2, 1))[1]));
            if (ux < 0)
                reversed = true;
            if (reversed && ux >= 0)
                return (x - ux / (ux - last) - val(r)) / (2 * val(r));
            if (!reversed && x > val(r) + 2)
                return 0;
            last = ux;
        }
        return -1;
    }
    // A narrow band of fluid samples for a separate surface stress analysis.
    void sample(std::string path) {
        std::ofstream out(path);
        if (!out)
            throw std::runtime_error("cannot write surface band");
        out << std::setprecision(17) << "x,y,z,rho1,ux,uy,uz,drho1,dux,duy,duz\n";
        for (int k = 1; k <= m; k++)
            for (int j = 1; j <= m; j++)
                for (int i = 1; i <= nx; i++) {
                    double x = i - .5 - center, y = j - .5, z = k - .5;
                    double h = std::sqrt(x * x + y * y + z * z) - val(r);
                    if (h <= 0 || h > 5)
                        continue;
                    auto v = moments(at(i, j, k));
                    out << x << ',' << y << ',' << z;
                    for (T c : v)
                        out << ',' << val(c);
                    for (T c : v)
                        out << ',' << der(c);
                    out << '\n';
                }
        if (!out)
            throw std::runtime_error("write failure");
    }
};
template <class T>
int run(int d, int up, int down, int width, double u, T nu, T r, int steps, int interval, bool quad,
        const std::string &path) {
    Domain<T> box(d, up, down, width, u, nu, r);
    T scale = .5 * pi * u * u * r * r;
    T accum = 0;
    std::cout << std::setprecision(16)
              << "step,sites,links,low,gap,cd,dcd,force,dforce,wake,probe,ux\n";
    for (int n = 1; n <= steps; n++) {
        accum = accum + box.advance(quad);
        if (n % interval != 0)
            continue;
        T f = accum / interval, cd = f / scale;
        auto v = box.moments(box.at(box.center + 2 * d, 1, 1));
        if (!std::isfinite(val(cd) + der(cd) + val(v[0]) + val(v[1])) || std::abs(val(v[0])) > .1 ||
            std::abs(val(v[1])) > .5)
            return 3;
        std::cout << n << ',' << box.solid.size() << ',' << box.wall.size() << ',' << box.low << ','
                  << box.gap << ',' << val(cd) << ',' << der(cd) << ',' << val(f) << ',' << der(f)
                  << ',' << box.wake() << ',' << val(v[0]) << ',' << val(v[1]) << '\n'
                  << std::flush;
        accum = 0;
    }
    if (!path.empty())
        box.sample(path);
    return 0;
}
} // namespace open_sphere
#ifndef ADNUM_OPEN_SPHERE_NO_MAIN
int main(int argc, char **argv) {
    using namespace open_sphere;
    if (argc != 12 && argc != 13)
        return 2;
    try {
        int d = std::stoi(argv[1]), up = std::stoi(argv[2]), down = std::stoi(argv[3]);
        int width = std::stoi(argv[4]), steps = std::stoi(argv[8]), interval = std::stoi(argv[9]);
        double u = std::stod(argv[5]), nu = std::stod(argv[6]), r = std::stod(argv[7]);
        std::string seed = argv[10], scheme = argv[11], path = argc == 13 ? argv[12] : "";
        if (scheme != "linear" && scheme != "quadratic")
            return 2;
        if (d < 6 || d > 40 || d % 2 || up < 2 || up > 32 || down < 3 || down > 48 || width < 4 ||
            width > 40 || !(u > 0 && u <= .1 && nu > .001 && nu < .5 && r > .4 * d && r < .6 * d) ||
            steps < 1 || steps > 50000 || interval < 1 || steps % interval ||
            (d * (up + down) + 2) * std::pow(d * width / 2 + 2, 2) > 10000000)
            return 2;
        if (seed == "off")
            return run(d, up, down, width, u, nu, r, steps, interval, scheme == "quadratic", path);
        if (seed != "r" && seed != "nu")
            return 2;
        return run(d, up, down, width, u, Jet(nu, seed == "nu"), Jet(r, seed == "r"), steps,
                   interval, scheme == "quadratic", path);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
#endif
