"""Markdown tables of the RTI3D GPU ladder runs for the report.

Usage: python rti_tables.py <workdir> <run> [<run> ...]
Prints two Markdown tables (run record, final diagnostics with growth rates).
"""

import csv
import json
import math
import os
import sys


def load(work, name):
    d = os.path.join(work, name)
    r = json.load(open(os.path.join(d, "result.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "history.csv"))))
    return r, rows


def runs_table(work, names):
    print(
        "| run | NL | dtype | At | Re | perturbation | DSM | cells | steps (t*) | wall s |"
        " ms/step | MLUPS | est GiB | peak alloc GiB | peak resv GiB | health | max Ma |"
        " phi min | phi max | mass rel err |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r, rows = load(work, n)
        m, cfg, sh = r["meta"], r["meta"]["config"], r["meta"]["shape"]
        re = float(cfg["re"])
        cells = sh[0] * sh[1] * sh[2]
        print(
            "| "
            + " | ".join(
                [
                    n,
                    str(cfg["nl"]),
                    m["dtype"],
                    str(cfg["atwood"]),
                    str(int(re)) if re.is_integer() else str(re),
                    cfg["perturbation"],
                    "on" if cfg["dsm"] else "off",
                    f"{cells:,}",
                    f"{r['actual_steps']} ({r['final']['t_star']:.2f})",
                    f"{r['wall_seconds']:.1f}",
                    f"{1000 * r['wall_seconds'] / max(r['actual_steps'], 1):.2f}",
                    f"{r['mlups_including_diagnostics_io']:.3f}",
                    f"{m['memory_estimate_bytes'] / 2**30:.3f}",
                    f"{r['gpu_peak_allocated'] / 2**30:.3f}",
                    f"{r['gpu_peak_reserved'] / 2**30:.3f}",
                    str(r["health_pass"]),
                    f"{r['max_ma']:.2e}",
                    f"{min(float(x['phi_min']) for x in rows):.1e}",
                    f"{max(float(x['phi_max']) for x in rows):.6f}",
                    f"{r['max_mass_error']:.2e}",
                ]
            )
            + " |"
        )


def finals_table(work, names):
    print(
        "| run | t* | spike front z/w | bubble front z/w | mixing-layer h/w | mode amplitude |"
        " mean kinetic energy | c_DSM | nu_t,max | growth t* 0.5-1.0 | growth t* 1.0-1.5 |"
        " inviscid sqrt(2 pi At) per t* |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r, rows = load(work, n)
        f, cfg = r["final"], r["meta"]["config"]
        by_t = {round(float(x["t_star"]), 6): float(x["mode_amplitude"]) for x in rows}
        s1 = s2 = "n/a"
        if (
            cfg["perturbation"] == "mode"
            and all(t in by_t for t in (0.5, 1.0, 1.5))
            and min(by_t.values()) > 0
        ):
            s1 = f"{math.log(by_t[1.0] / by_t[0.5]) / 0.5:.4f}"
            s2 = f"{math.log(by_t[1.5] / by_t[1.0]) / 0.5:.4f}"
        print(
            "| "
            + " | ".join(
                [
                    n,
                    f"{f['t_star']:.2f}",
                    f"{f['spike_z_over_w']:.4f}",
                    f"{f['bubble_z_over_w']:.4f}",
                    f"{f['mixing_width_over_w']:.4f}",
                    f"{f['mode_amplitude']:.4f}",
                    f"{f['kinetic']:.3e}",
                    f"{f['c_dsm']:.3e}",
                    f"{f['nu_t_max']:.3e}",
                    s1,
                    s2,
                    f"{math.sqrt(2 * math.pi * float(cfg['atwood'])):.4f}"
                    if cfg["perturbation"] == "mode"
                    else "n/a",
                ]
            )
            + " |"
        )


def main():
    work, names = sys.argv[1], sys.argv[2:]
    print("### Run record\n")
    runs_table(work, names)
    print("\n### Final diagnostics\n")
    finals_table(work, names)


if __name__ == "__main__":
    main()
