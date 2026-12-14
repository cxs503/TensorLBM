#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

constexpr int X[] = {0,  1, -1, 0, 0,  0, 0, 1, -1, 1,
                     -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr int Y[] = {0, 0, 0, 1, -1, 0, 0,  1, -1, -1,
                     1, 0, 0, 0, 0,  1, -1, 1, -1};
constexpr int Z[] = {0, 0, 0,  0,  0, 1, -1, 0,  0, 0,
                     0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr float W(int a) {
  return a == 0 ? 1.f / 3 : a <= 6 ? 1.f / 18 : 1.f / 36;
}
struct Cell {
  float f[19];
};

namespace {
// Populations store deviations from the reference weights. The reference
// mass is one. Pressure relative to hydrostatics is cs^2 sum(f).
struct Block {
  int nx, ny, nz, plane, N;
  float h, dt, om, g;
  bool top, bottom;
  std::vector<Cell> a, b;
  std::vector<int> list, ids;
  std::vector<float> eta, next, sponge, source;
  int dirs[19];
  Block(int xsize, int ysize, int zsize, float spacing, float timestep,
        float nu, bool surface, bool floor, const float *H, const float *volume,
        bool periodic)
      : nx(xsize), ny(ysize), nz(zsize), plane(nx * ny), N(nz * plane),
        h(spacing), dt(timestep), om(1 / (.5f + 3 * nu * dt / (h * h))),
        g(9.81f * dt * dt / h), top(surface), bottom(floor), a(N + plane),
        b(N + plane), ids(N, -1), eta(plane), next(plane), sponge(nx),
        source(N) {
    for (int q = 0; q < 19; q++)
      dirs[q] = X[q] + Y[q] * nx + Z[q] * plane;
    for (int j = 0; j < plane; j++) {
      if (top)
        eta[j] = H[j];
      else {
        int l = (j / nx) * 4 * nx + 2 * (j % nx);
        eta[j] = .25f * (H[l] + H[l + 1] + H[l + 2 * nx] + H[l + 2 * nx + 1]);
      }
    }
    for (int i = 0; i < N; i++) {
      int j = i % plane, x = j % nx, y = j / nx, z = i / plane;

      float rho = 3 * g * eta[j] / h;
      for (int q = 0; q < 19; q++)
        a[i].f[q] = W(q) * rho;
      bool edge = x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || z == 0 ||
                  z == nz - 1;
      if (volume)
        source[i] = .5f * (volume[i + (x == nx - 1 ? 1 - nx : 1)] -
                           volume[i + (x == 0 ? nx - 1 : -1)]);
      if (!edge)
        continue;
      ids[i] = list.size();
      for (int q = 0; q < 19; q++) {
        int u = x - X[q], v = y - Y[q], k = z - Z[q], r = q;
        if (u < 0)
          u += nx;
        if (u >= nx)
          u -= nx;
        if (v < 0 || v >= ny || (bottom && k < 0)) {
          int dy = (v < 0 || v >= ny) ? -Y[q] : Y[q],
              dz = bottom && k < 0 ? -Z[q] : Z[q];
          v = std::clamp(v, 0, ny - 1);
          if (bottom)
            k = std::max(0, k);
          for (int l = 0; l < 19; l++)
            if (X[l] == X[q] && Y[l] == dy && Z[l] == dz)
              r = l;
        }
        if (k < 0)
          k = nz;
        int o = k * plane + v * nx + u;
        list.push_back(Z[q] < 0 && top && k >= nz ? -1 : o * 19 + r);
      }
    }
    for (int x = 0; x < nx; x++) {
      float t = std::max(0.f, 1 - (std::min(nx - 1 - x, x) + .5f) * h / 8);
      sponge[x] = periodic ? 0 : 1 - std::exp(-t * t * dt * 18);
    }
  }
  void step(float old, float flow) {
    float gx = flow - old;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < ny * nz; row++)
      for (int x = 0; x < nx; x++) {
        int i = row * nx + x;

        Cell l;
        if (ids[i] < 0) {
#pragma GCC unroll 19
          for (int q = 0; q < 19; q++)
            l.f[q] = a[i - dirs[q]].f[q];
        } else {
          auto p = &list[ids[i]];
          for (int q = 0; q < 19; q++)
            l.f[q] = p[q] < 0 ? 0 : a[p[q] / 19].f[p[q] % 19];
        }
        bool surf = top && i >= N - plane;
        int j = i - (N - plane);
        if (surf) {
          float ux = 0, uy = 0, uz = 0;
          for (int q = 1; q < 19; q++) {
            float v = a[i].f[q];
            ux += v * X[q];
            uy += v * Y[q];
            uz += v * Z[q];
          }
          float r = 3 * g * eta[j] / h,
                uu = r - 1.5f * (ux * ux + uy * uy + uz * uz);
          for (int q : {6, 12, 13, 16, 17}) {
            float cu = X[q] * ux + Y[q] * uy - uz;
            l.f[q] =
                2 * W(q) * (uu + 4.5f * cu * cu) - a[i].f[1 + ((q - 1) ^ 1)];
          }
        }
        float r = l.f[0], u = 0, v = 0, w = 0;
#pragma GCC unroll 9
        for (int q = 1; q < 19; q += 2) {
          float s = l.f[q] + l.f[q + 1], p = l.f[q] - l.f[q + 1];
          r += s;
          u += p * X[q];
          v += p * Y[q];
          w += p * Z[q];
        }

        // Volume-displacement forcing, a mass source with no imposed momentum.
        // This is not a bounce-back wall or a resolved transom boundary layer.
        float src = flow * source[i];
        float damp = sponge[x];
        u += gx;
        u += damp * (flow - u);
        v *= 1 - damp;
        w *= 1 - damp;
        r *= 1 - damp;
        if (surf) {
          int east = j + (x == nx - 1 ? 1 - nx : 1);
          float below = 0;
          for (int q : {5, 6, 11, 12, 13, 14, 15, 16, 17, 18})
            below += Z[q] * a[i - plane].f[q];
          next[j] = (eta[j] + h * (1.5f * w - .5f * below) -
                     flow * (eta[east] - eta[j])) *
                    (1 - damp);
        }
        float base = r - 1.5f * (u * u + v * v + w * w);
        b[i].f[0] = (1 - om) * l.f[0] + om * W(0) * base + W(0) * src;
#pragma GCC unroll 9
        for (int q = 1; q < 19; q += 2) {
          float cu = X[q] * u + Y[q] * v + Z[q] * w;
          float even = (1 - om) * .5f * (l.f[q] + l.f[q + 1]) +
                       om * W(q) * (base + 4.5f * cu * cu);
          float odd = 3 * W(q) * cu;
          b[i].f[q] = even + odd + W(q) * src;
          b[i].f[q + 1] = even - odd + W(q) * src;
        }
      }
    a.swap(b);
    if (top)
      eta.swap(next);
  }
};

// Each coarse link transports its packet to four fine sites over two
// substeps. The reverse packet is the time and area mean on that face.
// The 8:1 cell volume ratio makes these equal extensive populations.
// Store the first down-going packet before advancing the fine level.
void couple(Block &f, Block &c, bool half) {
  for (int y = 0; y < c.ny; y++)
    for (int x = 0; x < c.nx; x++) {
      int m = 2 * y * f.nx + 2 * x, l = y * c.nx + x;

      // An oblique link crosses 1.5 fine pitches from centre to centre.
      // Streaming covers 2 on the down link and 1 on the up link. Move
      // each ghost packet by the missing signed half fine pitch (1/4 of
      // the coarse interval). At the slip planes mirror the transverse link.
      auto shift = [&](int q, int sign) {
        int u = (x + sign * X[q] + c.nx) % c.nx, v = y + sign * Y[q];
        int r = q;
        if (v < 0 || v >= c.ny) {
          v = y;
          for (int e = 15; e <= 18; e++)
            if (Y[e] == -Y[q] && Z[e] == Z[q])
              r = e;
        }
        return std::pair<int, int>{v * c.nx + u, r};
      };
      auto sum = [&](int idx, int q) {
        int i = 2 * (idx / c.nx) * f.nx + 2 * (idx % c.nx);
        return f.a[i].f[q] + f.a[i + 1].f[q] + f.a[i + f.nx].f[q] +
               f.a[i + f.nx + 1].f[q];
      };
      for (int q : {6, 12, 13, 16, 17}) {
        auto [j, r] = shift(q, 1);
        float &v = c.a[c.N + l].f[q];
        v = (half ? v : 0.f) + (.75f * sum(l, q) + .25f * sum(j, r)) * .125f;
      }
      for (int q : {5, 11, 14, 15, 18}) {
        auto [j, r] = shift(q, -1);
        float v = .75f * c.a[c.N - c.plane + l].f[q] +
                  .25f * c.a[c.N - c.plane + j].f[r];
        for (int i : {m, m + 1, m + f.nx, m + f.nx + 1})
          f.a[f.N + i].f[q] = v;
      }
    }
}
} // namespace
extern "C" int advance(int nx, int ny, int nz, int lower, float d, float dt,
                       float U, float, float nu, int steps, int ns,
                       const int *snap, const float *volume, const float *start,
                       float *record, int closed) {
  // Internal contiguous-array ABI for the CPU verification runner.
  // Negative status denotes invalid input (-2) or allocation failure (-1).
  if (!snap || !start || !volume || !record || nx < 2 || ny < 2 || nz < 2 ||
      lower < 0 || steps < 1 || ns < 1 || ns > steps ||
      !(d > 0 && dt > 0 && U >= 0) || !std::isfinite(d + dt + U) ||
      (lower && (nx % 2 || ny % 2 || nx < 4 || ny < 4)) ||
      (double(nx) + 2) * (double(ny) + 2) * (double(nz) + double(lower) + 4) >
          100000000 ||
      double(nx) * ny * ns > 2000000000 || (lower && steps % 2) ||
      U * dt / d > .12f || !(nu > 0) || !std::isfinite(nu))
    return -2;
  for (int k = 0; k < ns; k++)
    if (snap[k] <= 0 || snap[k] > steps || (k && snap[k] <= snap[k - 1]))
      return -2;
  for (int j = 0; j < nx * ny; j++)
    if (!std::isfinite(start[j]))
      return -2;
  for (int j = 0; j < nx * ny * nz; j++)
    if (!(volume[j] >= 0 && volume[j] <= 1))
      return -2;
  try {
    Block f(nx, ny, nz, d, dt, nu, true, !lower, start, volume, closed);
    Block c(nx / 2, ny / 2, lower, 2 * d, 2 * dt, nu, false, true, start,
            nullptr, closed);
    auto speed = [&](int t) {
      float x = std::min(1.f, t * dt / 4);
      return -U * dt / d * x * x * (3 - 2 * x);
    };
    int frame = 0;
    for (int t = 0; t < steps; t++) {
      if (lower) {
        couple(f, c, t % 2);
        if (t % 2)
          c.step(speed(t - 1), speed(t + 1));
      }
      f.step(speed(t), speed(t + 1));
      if (frame < ns && snap[frame] == t + 1)
        std::copy(f.eta.begin(), f.eta.end(), record + f.plane * frame++);
      if (t % 32 == 0 || t + 1 == steps)
        for (float h : f.eta)
          if (!std::isfinite(h) || std::abs(h) > 6)
            return t + 1;
    }
    for (auto block : {&f, &c})
      for (int j = 0; j < block->N; j++)
        for (float val : block->a[j].f)
          if (!std::isfinite(val))
            return steps;
    return 0;
  } catch (...) {
    return -1;
  }
}
