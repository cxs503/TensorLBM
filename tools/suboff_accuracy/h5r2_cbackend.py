"""Runtime-compiled CPU kernel backend for the H5-r2 runner.

The C source is embedded so the public deliverable remains a single Python
file.  Compilation happens in a temporary directory outside the worktree and
uses only the system compiler and OpenMP runtime.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


_C_SOURCE = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const int CX[19] = {0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};
static const int CY[19] = {0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};
static const int CZ[19] = {0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};
static const float W[19] = {
    1.0f/3.0f,
    1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,
    1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,
    1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,
    1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f
};
static const int OPP[19] = {0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17};
static const int FLIP_Z[19] = {0,1,2,3,4,6,5,7,8,9,10,13,14,11,12,17,18,15,16};

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}


static inline size_t cell_index(int z, int y, int x, int ny, int nx) {
    return ((size_t)z * (size_t)ny + (size_t)y) * (size_t)nx + (size_t)x;
}

static inline float equilibrium_population(int q, float ux, float uy, float uz) {
    float cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
    float u2 = ux * ux + uy * uy + uz * uz;
    return W[q] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
}

static double control_volume_force(
    const float *f_post,
    const float *f_new,
    const float *cv_old,
    const unsigned char *solid,
    int nx, int ny, int nz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int symmetry_z0, int skip_top, size_t cv_old_stride
) {
    const size_t n = (size_t)nx * (size_t)ny * (size_t)nz;
    const int cvdx = x1 - x0;
    const int cvdy = y1 - y0;
    const int cvdz = z1 - z0;
    const size_t cv_cells = (size_t)cvdx * (size_t)cvdy * (size_t)cvdz;
    double change = 0.0;
    double import = 0.0;

    for (int z = z0; z < z1; ++z) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const size_t idx = cell_index(z, y, x, ny, nx);
                if (solid[idx]) continue;
                const size_t local = (((size_t)(z - z0) * (size_t)cvdy) + (size_t)(y - y0)) * (size_t)cvdx + (size_t)(x - x0);
                for (int q = 0; q < 19; ++q) {
                    change += (double)(f_new[q * n + idx] - cv_old[q * cv_old_stride + local]) * (double)CX[q];
                }
            }
        }
    }

    for (int z = symmetry_z0 ? z0 : z0 - 1; z <= z1; ++z) {
        for (int y = y0 - 1; y <= y1; ++y) {
            for (int x = x0 - 1; x <= x1; ++x) {
                const size_t src = cell_index(z, y, x, ny, nx);
                const int src_in = (z >= z0 && z < z1 && y >= y0 && y < y1 && x >= x0 && x < x1);
                for (int q = 0; q < 19; ++q) {
                    const int dz = z + CZ[q];
                    const int dy = y + CY[q];
                    const int dx = x + CX[q];
                    if (dz < 0 || dz >= nz || dy < 0 || dy >= ny || dx < 0 || dx >= nx) continue;
                    if (skip_top && ((z == z1 - 1 && dz == z1) || (z == z1 && dz == z1 - 1))) continue;
                    const int dst_in = (dz >= z0 && dz < z1 && dy >= y0 && dy < y1 && dx >= x0 && dx < x1);
                    if (!src_in && dst_in) {
                        import += (double)f_post[q * n + src] * (double)CX[q];
                    } else if (src_in && !dst_in) {
                        import -= (double)f_post[q * n + src] * (double)CX[q];
                    }
                }
            }
        }
    }
    return import - change;
}

int h5r2_simulate(
    int nx, int ny, int nz,
    int steps, int warmup, int sample_interval,
    float u_in, float tau, float force_denominator,
    const unsigned char *solid,
    const float *initial_f,
    const int *solid_idx, int nsolid,
    const int *link_offset, const int *link_idx, const int *link_up, const float *link_q,
    int wall_type,
    int symmetry_z0, float force_scale,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double wall_budget,
    float *final_f,
    double *ct_samples, int *sample_steps, int max_samples,
    int *completed_steps, int *nsamples, int *reason,
    double *initial_mass, double *final_mass, double *wall_seconds
) {
    const size_t n = (size_t)nx * (size_t)ny * (size_t)nz;
    const size_t total = (size_t)19 * n;
    const int cvdx = x1 - x0;
    const int cvdy = y1 - y0;
    const int cvdz = z1 - z0;
    const size_t cv_cells = (size_t)cvdx * (size_t)cvdy * (size_t)cvdz;
    float *f = (float *)malloc(total * sizeof(float));
    float *f_new = (float *)malloc(total * sizeof(float));
    float *cv_old = (float *)malloc((size_t)19 * cv_cells * sizeof(float));
    if (!f || !f_new || !cv_old) {
        free(f); free(f_new); free(cv_old);
        return 2;
    }

    float feq_in[19];
    float feq_rest[19];
    for (int q = 0; q < 19; ++q) {
        feq_in[q] = equilibrium_population(q, u_in, 0.0f, 0.0f);
        feq_rest[q] = equilibrium_population(q, 0.0f, 0.0f, 0.0f);
    }

    if (initial_f != NULL) {
        memcpy(f, initial_f, total * sizeof(float));
    } else {
        #pragma omp parallel for collapse(2)
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const size_t idx = cell_index(z, y, x, ny, nx);
                    const float *eq = solid[idx] ? feq_rest : feq_in;
                    for (int q = 0; q < 19; ++q) f[q * n + idx] = eq[q];
                }
            }
        }
    }

    *initial_mass = (double)n;
    *completed_steps = 0;
    *nsamples = 0;
    *reason = 0;
    const double started = now_seconds();

    for (int step = 1; step <= steps; ++step) {
        if (wall_budget > 0.0 && (step % 50 == 0) && now_seconds() - started >= wall_budget) {
            *reason = 1;
            break;
        }
        const int is_sample = step > warmup && ((step - warmup - 1) % sample_interval == 0);

        if (is_sample) {
            #pragma omp parallel for collapse(2)
            for (int z = z0; z < z1; ++z) {
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        const size_t idx = cell_index(z, y, x, ny, nx);
                        const size_t local = (((size_t)(z - z0) * (size_t)cvdy) + (size_t)(y - y0)) * (size_t)cvdx + (size_t)(x - x0);
                        for (int q = 0; q < 19; ++q) cv_old[q * cv_cells + local] = f[q * n + idx];
                    }
                }
            }
        }

        #pragma omp parallel for
        for (int s = 0; s < nsolid; ++s) {
            const size_t idx = (size_t)solid_idx[s];
            for (int q = 0; q < 19; ++q) f[q * n + idx] = feq_rest[q];
        }

        #pragma omp parallel for collapse(2)
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const size_t idx = cell_index(z, y, x, ny, nx);
                    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
                    for (int q = 0; q < 19; ++q) {
                        const float fq = f[q * n + idx];
                        rho += fq;
                        jx += fq * (float)CX[q];
                        jy += fq * (float)CY[q];
                        jz += fq * (float)CZ[q];
                    }
                    const float inv_rho = 1.0f / rho;
                    const float ux = jx * inv_rho;
                    const float uy = jy * inv_rho;
                    const float uz = jz * inv_rho;
                    for (int q = 0; q < 19; ++q) {
                        const float feq = rho * equilibrium_population(q, ux, uy, uz);
                        const size_t pos = q * n + idx;
                        f[pos] -= (f[pos] - feq) / tau;
                    }
                }
            }
        }

        #pragma omp parallel for
        for (int qz = 0; qz < 19 * nz; ++qz) {
            const int q = qz / nz;
            const int z = qz % nz;
            const int zbeg = CZ[q] > 0 ? CZ[q] : 0;
            const int zend = CZ[q] < 0 ? nz + CZ[q] : nz;
            if (z < zbeg || z >= zend) continue;
            const int sz = z - CZ[q];
            const int ybeg = CY[q] > 0 ? CY[q] : 0;
            const int yend = CY[q] < 0 ? ny + CY[q] : ny;
            const int xbeg = CX[q] > 0 ? CX[q] : 0;
            const int xend = CX[q] < 0 ? nx + CX[q] : nx;
            for (int y = ybeg; y < yend; ++y) {
                const int sy = y - CY[q];
                for (int x = xbeg; x < xend; ++x) {
                    const int sx = x - CX[q];
                    f_new[q * n + cell_index(z, y, x, ny, nx)] = f[q * n + cell_index(sz, sy, sx, ny, nx)];
                }
            }
        }

        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                const size_t dst = cell_index(z, y, 0, ny, nx);
                for (int q = 0; q < 19; ++q) f_new[q * n + dst] = feq_in[q];
            }
        }
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int q = 0; q < 19; ++q) {
                    f_new[q * n + cell_index(z, y, nx - 1, ny, nx)] = f_new[q * n + cell_index(z, y, nx - 2, ny, nx)];
                }
            }
        }
        for (int z = 0; z < nz; ++z) {
            for (int x = 0; x < nx; ++x) {
                for (int q = 0; q < 19; ++q) {
                    f_new[q * n + cell_index(z, 0, x, ny, nx)] = feq_in[q];
                    f_new[q * n + cell_index(z, ny - 1, x, ny, nx)] = feq_in[q];
                }
            }
        }
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                for (int q = 0; q < 19; ++q) {
                    if (!symmetry_z0) f_new[q * n + cell_index(0, y, x, ny, nx)] = feq_in[q];
                    f_new[q * n + cell_index(nz - 1, y, x, ny, nx)] = feq_in[q];
                }
            }
        }
        if (wall_type == 0) {
            #pragma omp parallel for
            for (int s = 0; s < nsolid; ++s) {
                const size_t idx = (size_t)solid_idx[s];
                float values[19];
                for (int q = 0; q < 19; ++q) values[q] = f_new[q * n + idx];
                for (int q = 0; q < 19; ++q) f_new[OPP[q] * n + idx] = values[q];
            }
        } else {
            #pragma omp parallel for
            for (int q = 1; q < 19; ++q) {
                for (int l = link_offset[q]; l < link_offset[q + 1]; ++l) {
                    const size_t idx = (size_t)link_idx[l];
                    const size_t up = (size_t)link_up[l];
                    const float qv = link_q[l];
                    const float fd = f[q * n + idx];
                    const float fdu = f[q * n + up];
                    const float fo = f[OPP[q] * n + idx];
                    float fbc;
                    if (qv < 0.5f) {
                        fbc = 2.0f * qv * fd + (1.0f - 2.0f * qv) * fdu;
                    } else {
                        const float denom = 2.0f * qv;
                        fbc = fd / denom + (denom - 1.0f) / denom * fo;
                    }
                    f_new[OPP[q] * n + idx] = fbc;
                }
            }
        }

        if (symmetry_z0) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    for (int q = 0; q < 19; ++q) {
                        if (CZ[q] > 0) {
                            f_new[q * n + cell_index(0, y, x, ny, nx)] = f_new[FLIP_Z[q] * n + cell_index(0, y, x, ny, nx)];
                        }
                    }
                }
            }
        }

        if (is_sample && *nsamples < max_samples) {
            double fx;
            if (symmetry_z0) {
                const double upper = control_volume_force(f, f_new, cv_old, solid, nx, ny, nz, x0, x1, y0, y1, z0, z1, 1, 0, cv_cells);
                const double center = control_volume_force(f, f_new, cv_old, solid, nx, ny, nz, x0, x1, y0, y1, z0, z0 + 1, 1, 1, cv_cells);
                fx = 2.0 * upper - center;
            } else {
                fx = control_volume_force(f, f_new, cv_old, solid, nx, ny, nz, x0, x1, y0, y1, z0, z1, 0, 0, cv_cells);
            }
            ct_samples[*nsamples] = force_scale * fx / (double)force_denominator;
            sample_steps[*nsamples] = step;
            ++(*nsamples);
        }

        if (step % 200 == 0) {
            double mass = 0.0;
            #pragma omp parallel for reduction(+:mass)
            for (size_t i = 0; i < total; ++i) mass += (double)f_new[i];
            const float scale = (float)((double)n / mass);
            #pragma omp parallel for
            for (size_t i = 0; i < total; ++i) f_new[i] *= scale;
        }

        float *tmp = f;
        f = f_new;
        f_new = tmp;
        *completed_steps = step;

        if (step % 500 == 0 || step == steps) {
            const double elapsed = now_seconds() - started;
            #pragma omp critical
            {
                printf("{\"event\":\"H5R2_C_PROGRESS\",\"step\":%d,\"requested_steps\":%d,\"samples\":%d,\"elapsed_s\":%.6f}\n", step, steps, *nsamples, elapsed);
                fflush(stdout);
            }
        }
    }

    double mass = 0.0;
    #pragma omp parallel for reduction(+:mass)
    for (size_t i = 0; i < total; ++i) mass += (double)f[i];
    *final_mass = mass;
    *wall_seconds = now_seconds() - started;
    memcpy(final_f, f, total * sizeof(float));
    free(f);
    free(f_new);
    free(cv_old);
    return 0;
}
'''


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    fn = lib.h5r2_simulate
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def _compile() -> tuple[ctypes.CDLL, str]:
    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    precompiled = Path(__file__).with_name("h5r2_kernel.bin")
    if precompiled.exists():
        return _configure(ctypes.CDLL(str(precompiled))), digest
    candidates = []
    for base in (
        Path.cwd(),
        Path.cwd().parent,
        Path(tempfile.gettempdir()),
        Path("/dev/shm"),
        Path.home(),
    ):
        if base not in candidates:
            candidates.append(base)
    last_error = None
    for base in candidates:
        try:
            cache = Path(tempfile.mkdtemp(prefix=".h5r2_kernel_", dir=str(base)))
        except OSError as exc:
            last_error = exc
            continue
        source = cache / "kernel.c"
        library = cache / "kernel.so"
        try:
            source.write_text(_C_SOURCE)
            compiler = os.environ.get("CC", "cc")
            env = dict(os.environ)
            env["TMPDIR"] = str(cache)
            subprocess.run(
                [compiler, "-O3", "-march=native", "-funroll-loops", "-fopenmp", "-shared", "-fPIC", str(source), "-o", str(library), "-lm"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            lib = _configure(ctypes.CDLL(str(library)))
            return lib, digest
        except (OSError, subprocess.CalledProcessError) as exc:
            last_error = exc
        finally:
            source.unlink(missing_ok=True)
            library.unlink(missing_ok=True)
            try:
                cache.rmdir()
            except OSError:
                pass
    raise last_error if last_error is not None else OSError("no writable compile directory")


def run_c_backend(
    *,
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    warmup: int,
    sample_interval: int,
    u_in: float,
    tau: float,
    force_denominator: float,
    solid: np.ndarray,
    initial_f: np.ndarray | None,
    solid_idx: np.ndarray,
    links: list[dict],
    wall: str,
    symmetry_z0: bool,
    force_scale: float,
    cv_bounds: dict,
    wall_budget: float,
) -> dict:
    lib, digest = _compile()
    solid_u8 = np.ascontiguousarray(solid, dtype=np.uint8)
    solid_i32 = np.ascontiguousarray(solid_idx, dtype=np.int32)
    offsets = [0]
    idx_parts = []
    up_parts = []
    q_parts = []
    for direction in range(19):
        link = next((item for item in links if item["direction"] == direction), None)
        if link is None:
            offsets.append(offsets[-1])
            continue
        idx_parts.append(np.ascontiguousarray(link["flat_idx"], dtype=np.int32))
        up_parts.append(np.ascontiguousarray(link["upstream_flat_idx"], dtype=np.int32))
        q_parts.append(np.ascontiguousarray(link["q"], dtype=np.float32))
        offsets.append(offsets[-1] + len(link["q"]))
    link_idx = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int32)
    link_up = np.concatenate(up_parts) if up_parts else np.empty(0, dtype=np.int32)
    link_q = np.concatenate(q_parts) if q_parts else np.empty(0, dtype=np.float32)
    link_offset = np.ascontiguousarray(offsets, dtype=np.int32)

    sample_capacity = max(1, (steps - warmup + sample_interval - 1) // sample_interval + 16)
    ct_samples = np.empty(sample_capacity, dtype=np.float64)
    sample_steps = np.empty(sample_capacity, dtype=np.int32)
    final_f = np.empty((19, nz, ny, nx), dtype=np.float32)
    completed_steps = ctypes.c_int()
    nsamples = ctypes.c_int()
    reason = ctypes.c_int()
    initial_mass = ctypes.c_double()
    final_mass = ctypes.c_double()
    wall_seconds = ctypes.c_double()

    def ptr(array: np.ndarray):
        return ctypes.c_void_p(array.ctypes.data)

    rc = lib.h5r2_simulate(
        nx, ny, nz,
        steps, warmup, sample_interval,
        float(u_in), float(tau), float(force_denominator),
        ptr(solid_u8), ptr(initial_f) if initial_f is not None else None, ptr(solid_i32), len(solid_i32),
        ptr(link_offset), ptr(link_idx), ptr(link_up), ptr(link_q),
        0 if wall == "stair" else 1,
        1 if symmetry_z0 else 0, float(force_scale),
        cv_bounds["x0"], cv_bounds["x1"], cv_bounds["y0"], cv_bounds["y1"], cv_bounds["z0"], cv_bounds["z1"],
        float(wall_budget),
        ptr(final_f), ptr(ct_samples), ptr(sample_steps), sample_capacity,
        ctypes.byref(completed_steps), ctypes.byref(nsamples), ctypes.byref(reason),
        ctypes.byref(initial_mass), ctypes.byref(final_mass), ctypes.byref(wall_seconds),
    )
    if rc != 0:
        raise RuntimeError(f"C backend returned rc={rc}")
    count = nsamples.value
    return {
        "final_f": final_f,
        "samples": [
            [int(sample_steps[i]), float(ct_samples[i]), float(ct_samples[i] * force_denominator)]
            for i in range(count)
        ],
        "completed_steps": completed_steps.value,
        "termination_reason": "wall_budget" if reason.value == 1 else "completed",
        "initial_mass": initial_mass.value,
        "final_mass": final_mass.value,
        "wall_seconds": wall_seconds.value,
        "backend_sha256": digest,
    }
