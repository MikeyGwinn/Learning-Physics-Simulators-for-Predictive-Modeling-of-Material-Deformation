"""Summarize the ET-10 calibration runs made by scripts/et10_calibration.sh and suggest round-2 values.

For every run folder (named E*, F*, M*, S*) it reads rve_et10.i (parameters) and rve_et10_out.csv
(postprocessors every step; stress in MPa, strain = top displacement / Lrve) and prints:
  - whether the run is done: reached its final strain, or stopped by the stop rule (stress below
    stop_frac times its peak);
  - the RVE modulus, in GPa: the slope of stress vs strain through the origin over the steps before
    damage starts (max_c < 0.01, strain <= 2e-4), times (1 - nu^2). The runs are 2D plane strain with
    the sides free, where the slope is E / (1 - nu^2), so this converts it to a Young's modulus that
    compares with measured values;
  - the peak stress (MPa) and the strain at the peak, once the run is past its peak (finished, or
    stress fallen below 90% of the highest value so far); before that only the stress so far.
Then:
  - E runs: the solid modulus E that would give the target RVE modulus (default ET-10's 10.8 GPa);
    the elastic response is linear in E, so one scale factor does it.
  - F runs past their peak, with --strength-target: the gc that would give that peak stress, using
    peak ~ sqrt(gc) at fixed ell and E (to be confirmed with one run).
  - M0 and S0, once past their peak: peak difference from F0 and from the F mean (requirements: under 5%).
Usage: python3 calibration_summary.py RUNS_DIR [--modulus-target-gpa 10.8] [--strength-target-mpa X]
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np


def parameters(path):
    """Top-level 'name = value' lines of a MOOSE input, as floats where possible."""
    values = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^(\w+)\s*=\s*([^\s#]+)", line)
        if m:
            try:
                values[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return values


def summarize_run(folder):
    p = parameters(folder / "rve_et10.i")
    rows = list(csv.DictReader(open(folder / "rve_et10_out.csv")))
    strain = np.array([float(r["strain"]) for r in rows])
    stress = np.array([float(r["stress"]) for r in rows])
    damage = np.array([float(r["max_c"]) for r in rows])
    elastic = (strain > 0) & (strain <= 2e-4) & (damage < 0.01)
    slope = (strain[elastic] @ stress[elastic]) / (strain[elastic] @ strain[elastic]) if elastic.any() else np.nan
    peak = int(np.argmax(stress))
    stopped = p.get("stop_frac", 0) > 0 and stress[-1] < p["stop_frac"] * stress[peak]  # stop rule fired
    done = stopped or strain[-1] >= p["u_end"] / p["Lrve"] * (1 - 1e-6)
    return {"name": folder.name, "params": p, "done": done, "past_peak": done or stress[-1] < 0.9 * stress[peak],
            "final_strain": strain[-1], "modulus_gpa": slope * (1 - p["nu"] ** 2) / 1000,
            "peak_mpa": stress[peak], "peak_strain": strain[peak]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize ET-10 calibration runs.")
    parser.add_argument("runs")
    parser.add_argument("--modulus-target-gpa", type=float, default=10.8, help="ET-10 bulk Young's modulus")
    parser.add_argument("--strength-target-mpa", type=float, help="ET-10 strength target for the RVE peak stress")
    args = parser.parse_args(argv)
    runs = {}
    for folder in sorted(Path(args.runs).iterdir()):
        if folder.is_dir() and folder.name[:1] in "EFMS" and (folder / "rve_et10_out.csv").exists():
            runs[folder.name] = r = summarize_run(folder)
            p = r["params"]
            peak = (f"peak {r['peak_mpa']:.2f} MPa at strain {r['peak_strain']:.5f}" if r["past_peak"]
                    else f"peak not reached yet ({r['peak_mpa']:.2f} MPa so far)")
            print(f"{r['name']:4s} seed {p['seed']:.0f} h {p['h']:g} Lrve {p['Lrve']:g} E {p['E']:g} gc {p['gc']:g} "
                  f"ell {p['ell']:g} visco {p['visco']:g} nl_its {p.get('nl_its', 15):g} | {'done' if r['done'] else 'running'} (strain {r['final_strain']:.5f}) | "
                  f"modulus {r['modulus_gpa']:.2f} GPa | {peak}")
    if not runs:
        print(f"no finished runs with rve_et10_out.csv in {args.runs}")
        return
    elastic = [r for n, r in runs.items() if n.startswith("E") and np.isfinite(r["modulus_gpa"])]
    if elastic:
        mean = np.mean([r["modulus_gpa"] for r in elastic])
        E = elastic[0]["params"]["E"]
        print(f"\nRVE modulus {mean:.2f} GPa (mean of {len(elastic)}); for {args.modulus_target_gpa} GPa "
              f"set E = {E * args.modulus_target_gpa / mean:.0f} MPa (now {E:g})")
    fracture = [r for n, r in runs.items() if n.startswith("F") and r["past_peak"]]
    if fracture:
        peaks = [r["peak_mpa"] for r in fracture]
        print(f"F peak stress {np.mean(peaks):.2f} MPa (range {min(peaks):.2f}-{max(peaks):.2f}, "
              f"{len(peaks)} runs past their peak)")
        if args.strength_target_mpa:
            gc = fracture[0]["params"]["gc"]
            print(f"for a {args.strength_target_mpa} MPa peak set gc = "
                  f"{gc * (args.strength_target_mpa / np.mean(peaks)) ** 2:.3g} MPa*um (now {gc:g}); confirm with one run")
        for name, label in (("M0", "mesh h = 0.5 um"), ("S0", "0.5 mm square")):
            if name in runs and not runs[name]["past_peak"]:
                print(f"{name} ({label}): not past its peak yet")
            elif name in runs and "F0" in runs and runs["F0"]["past_peak"]:
                d0 = runs[name]["peak_mpa"] / runs["F0"]["peak_mpa"] - 1
                dm = runs[name]["peak_mpa"] / np.mean(peaks) - 1
                print(f"{name} ({label}): peak {d0:+.1%} vs F0, {dm:+.1%} vs F mean (criterion: within 5%)")


if __name__ == "__main__":
    main()
