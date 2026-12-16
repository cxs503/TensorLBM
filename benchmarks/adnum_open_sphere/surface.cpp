// ADNUM R33c. A generic surface packet supplies the wall or immersed markers.
#define ADNUM_OPEN_SPHERE_NO_MAIN
#include "open_sphere.cpp"
#include <map>
#include <set>
#include <type_traits>
namespace open_sphere {
static void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
template <class T> T scalar(double x, double dx) {
    if constexpr (std::is_same_v<T, Jet>)
        return {x, dx};
    else
        return x;
}
template <class T> struct Immersed : Domain<T> {
    using D = Domain<T>;
    using Vec = std::array<T, 3>;
    struct Node {
        int index;
        Vec weight;
    };
    std::vector<std::vector<Node>> markers;
    std::vector<int> cells;
    std::array<std::vector<T>, 3> L;
    std::vector<Vec> velocity, correction, rhs;
    bool hard;
    double penalty, err = 0, slip = 0;
    using D::a;
    using D::at;
    using D::center;
    using D::m;
    using D::nx;
    static T kernel(T x) {
        if (val(x) < 0)
            x = -1 * x;
        // Keys cubic, a=-1/2. C1, compact, with exact partition of unity.
        if (val(x) < 1)
            return 1 + x * x * (1.5 * x - 2.5);
        if (val(x) < 2)
            return -.5 * (x - 1) * (x - 2) * (x - 2);
        return T(0);
    }
    void prepare(std::istream &in, int count) {
        std::map<int, int> ids;
        markers.resize(count);
        for (auto &row : markers) {
            T p[3];
            int b[3];
            for (int axis = 0; axis < 3; axis++) {
                double x, t;
                check(bool(in >> x >> t) && std::isfinite(x + t) && std::abs(x) < m - 3 &&
                          std::abs(t) < 50 && (axis == 0 || x >= 0),
                      "marker");
                p[axis] = scalar<T>(x, t);
                b[axis] = int(std::floor(x - .5));
            }
            std::map<int, Vec> acc;
            for (int i = b[0] - 1; i <= b[0] + 2; i++)
                for (int j = b[1] - 1; j <= b[1] + 2; j++)
                    for (int k = b[2] - 1; k <= b[2] + 2; k++) {
                        int l = at(i + center + 1, j < 0 ? -j : j + 1, k < 0 ? -k : k + 1);
                        auto it = ids.emplace(l, int(cells.size()));
                        if (it.second)
                            cells.push_back(l);
                        T v = kernel(p[0] - (i + .5)) * kernel(p[1] - (j + .5)) *
                              kernel(p[2] - (k + .5));
                        auto &wgt = acc[it.first->second];
                        for (int d = 0; d < 3; d++)
                            wgt[d] = wgt[d] + ((d == 1 && j < 0) || (d == 2 && k < 0) ? -1 : 1) * v;
                    }
            T sum = 0;
            for (const auto &[i, c] : acc) {
                row.push_back({i, c});
                sum = sum + c[0];
            }
            check(std::abs(val(sum) - 1) < 1e-11 && std::abs(der(sum)) < 1e-10, "partition");
        }
        velocity.resize(cells.size());
        correction.resize(cells.size());
        rhs.resize(count);
        // Fixed geometry. Factor J J^T + epsilon I once, including the tangent.
        for (int d = 0; d < 3; d++) {
            auto &l = L[d];
            l.resize(count * count);
            for (int i = 0; i < count; i++)
                for (int j = 0; j <= i; j++) {
                    T s = i == j ? penalty : 0;
                    auto u = markers[i].begin(), v = markers[j].begin();
                    while (u != markers[i].end() && v != markers[j].end()) {
                        if (u->index < v->index)
                            ++u;
                        else if (u->index > v->index)
                            ++v;
                        else {
                            s = s + u->weight[d] * v->weight[d];
                            ++u;
                            ++v;
                        }
                    }
                    for (int k = 0; k < j; k++)
                        s = s - l[i * count + k] * l[j * count + k];
                    if (i == j)
                        check(val(s) > 1e-10, "singular markers");
                    l[i * count + j] = i == j ? root(s) : s / l[j * count + j];
                }
        }
    }
    void cut(std::istream &in, int count) {
        std::set<int> sites;
        std::set<std::pair<int, int>> used;
        auto point = [&]() {
            int x, y, z;
            check(bool(in >> x >> y >> z) && std::abs(double(x)) < m - 3 && y >= 0 && y < m - 3 &&
                      z >= 0 && z < m - 3,
                  "site");
            return at(x + center + 1, y + 1, z + 1);
        };
        for (int n = 0; n < count; n++)
            check(sites.insert(point()).second, "duplicate solid");
        this->solid.assign(sites.begin(), sites.end());
        int links;
        check(bool(in >> links) && links > 0 && links < 100000, "links");
        for (int n = 0; n < links; n++) {
            int i = point(), q;
            double h, t;
            check(bool(in >> q >> h >> t) && q >= 1 && q < 19 && h > 0 && h < 2 &&
                      std::isfinite(t) && !sites.count(i) && used.insert({i, q}).second,
                  "link");
            int k = i / this->stride, j = i % this->stride / this->p, x = i % this->p;
            auto behind = [&](int n, int dir) {
                return this->mirror(x - n * cx[q], j - n * cy[q], k - n * cz[q], dir);
            };
            check(sites.count(behind(-1, q).index) && !sites.count(behind(1, q).index) &&
                      !sites.count(behind(2, q).index),
                  "invalid cut topology");
            this->wall.push_back(
                {i, q, scalar<T>(h, t), behind(1, q), behind(2, q), behind(1, opp(q))});
            this->low += h < 1;
        }
        for (int k = 1; k <= m; k++)
            for (int j = 1; j <= m; j++)
                for (int x = center - m + 1; x <= center + m; x++) {
                    int i = at(x, j, k);
                    if (sites.count(i))
                        continue;
                    for (int q = 1; q < 19; q++)
                        if (sites.count(this->mirror(x + cx[q], j + cy[q], k + cz[q], q).index))
                            check(used.count({i, q}), "missing cut");
                }
    }
    Immersed(int d, double u, T nu, T radius, std::istream &in)
#ifdef ADNUM_WIDE
        : D(d, 6, 12, 12, u, nu, radius, false) {
#else
        : D(d, 4, 8, 8, u, nu, radius, false) {
#endif
        std::string tag;
        int n;
        check(bool(in >> tag >> n >> penalty) && n > 0, "surface header");
        hard = tag == "CUT1";
        if (hard) {
            check(n <= 100000 && penalty == 0, "cut header");
            cut(in, n);
        } else {
            check(tag == "IBM1" && n <= (d > 24 ? 768 : 512) && penalty > 0 && penalty <= .1,
                  "marker header");
            prepare(in, n);
        }
        std::string extra;
        check(!(in >> extra), "trailing data");
    }
    T advance_surface() {
        T f = this->advance(true);
        if (hard)
            return f;
        int n = int(markers.size());
        for (size_t i = 0; i < cells.size(); i++) {
            auto v = this->moments(cells[i]);
            velocity[i] = {v[1], v[2], v[3]};
            correction[i] = {};
        }
        for (int d = 0; d < 3; d++) {
            auto &l = L[d];
            for (int i = 0; i < n; i++) {
                T s = 0;
                for (auto &a : markers[i])
                    s = s + a.weight[d] * velocity[a.index][d];
                for (int k = 0; k < i; k++)
                    s = s - l[i * n + k] * rhs[k][d];
                rhs[i][d] = s / l[i * n + i];
            }
            for (int i = n - 1; i >= 0; i--) {
                T s = rhs[i][d];
                for (int k = i + 1; k < n; k++)
                    s = s - l[k * n + i] * rhs[k][d];
                T c = s / l[i * n + i];
                rhs[i][d] = c;
                if (d == 0)
                    f = f + c;
                for (auto &a : markers[i]) {
                    auto &b = correction[a.index][d];
                    b = b + a.weight[d] * c;
                }
            }
        }
        T budget = 0;
        for (size_t i = 0; i < cells.size(); i++) {
            auto &v = correction[i];
            budget = budget + v[0];
            for (int q = 1; q < 19; q++)
                a[q][cells[i]] =
                    a[q][cells[i]] - 3 * w(q) * (cx[q] * v[0] + cy[q] * v[1] + cz[q] * v[2]);
        }
        err = std::max({err, std::abs(val(budget - f)), std::abs(der(budget - f))});
        slip = 0;
        for (int i = 0; i < n; i++)
            for (int d = 0; d < 3; d++) {
                T s = 0;
                for (auto &a : markers[i])
                    s = s + a.weight[d] * (velocity[a.index][d] - correction[a.index][d]);
                slip = std::max(slip, std::abs(val(s)));
                T residual = s - penalty * rhs[i][d];
                err = std::max({err, std::abs(val(residual)), std::abs(der(residual))});
            }
        return 4 * f;
    }
};
template <class T> void simulate(int d, T r, T nu, int steps, int interval, std::istream &in) {
    const double u = .08;
    Immersed<T> box(d, u, nu, r, in);
    T force = 0;
    std::cout << std::setprecision(17)
              << "step,cd,dcd,fx,dfx,sites,links,low,markers,slip,error,probe,ux\n";
    for (int t = 1; t <= steps; t++) {
        force = force + box.advance_surface();
        if (t % interval)
            continue;
        T f = force / interval, cd = f / (.5 * pi * u * u * r * r);
        auto v = box.moments(box.at(box.center + 2 * d, 1, 1));
        check(std::isfinite(val(cd) + der(cd) + val(v[0]) + val(v[1])) &&
                  std::abs(val(v[0])) < .1 && std::abs(val(v[1])) < .5 && box.err < 1e-8,
              "unstable");
        std::cout << t << ',' << val(cd) << ',' << der(cd) << ',' << val(f) << ',' << der(f) << ','
                  << box.solid.size() << ',' << box.wall.size() << ',' << box.low << ','
                  << box.markers.size() << ',' << box.slip << ',' << box.err << ',' << val(v[0])
                  << ',' << val(v[1]) << '\n'
                  << std::flush;
        force = 0;
    }
}
} // namespace open_sphere
int main(int argc, char **argv) {
    using namespace open_sphere;
    try {
        if (argc != 8)
            return 2;
        int d = std::stoi(argv[1]), n = std::stoi(argv[4]), k = std::stoi(argv[5]);
        double r = std::stod(argv[2]), nu = std::stod(argv[3]);
        // D32 uses 21,753,608 padded sites in the large box. Limit the extension
        // to unseeded runs. Retain the earlier diameter bound in default builds.
#ifdef ADNUM_WIDE
        const int dmax = std::string(argv[6]) == "off" ? 32 : 24;
#else
        const int dmax = 24;
#endif
        check(d >= 6 && d <= dmax && d % 2 == 0 && r > .41 * d && r < .59 * d && nu > .001 &&
                  nu < .5 && n > 0 && n <= 20000 && k > 0 && n % k == 0,
              "arguments");
        std::string mode = argv[6];
        std::ifstream in(argv[7]);
        check(bool(in), "packet");
        if (mode == "off")
            simulate(d, r, nu, n, k, in);
        else {
            check(mode == "r" || mode == "joint" || mode == "nu" || mode == "shape", "seed");
            simulate(d, Jet(r, mode == "r" || mode == "joint" ? 1 : 0),
                     Jet(nu, mode == "nu" ? 1 : (mode == "joint" ? nu / r : 0)), n, k, in);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
