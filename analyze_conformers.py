#!/usr/bin/env python3
"""
analyze_conformers.py -- turn a finished DFT batch into rotamer populations.

Three things that are easy to get wrong, all handled here:
  1. Re-classifies the OPTIMISED geometries -- a structure can change omega or
     flip its N-H during optimisation, so the starting label may be wrong.
  2. De-duplicates -- different starting points routinely converge to the same
     minimum, and counting both double-counts that basin.
  3. Boltzmann-SUMS within each basin. Free energies do not average.

Structures that crashed, failed to converge, or carry an imaginary frequency
are skipped and listed. Needs classify_ensemble.py alongside it; numpy only.

    analyze_conformers.py --rundir run_wb --joblist wb_inp/joblist.txt \\
                          --csv populations_wb.csv
"""

import argparse
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from classify_ensemble import (find_atoms, dihedral, cremer_pople,
                                   pucker_label, rotamer_letter,
                                   nh_orientation, HARTREE_TO_KCAL)
except ImportError:
    sys.exit("classify_ensemble.py must be in the same directory as this script")

R_KCAL = 0.0019872041

GIBBS_RE = re.compile(r"Final Gibbs free energy\s*\.*\s*(-?\d+\.\d+)")
DONE_RE = re.compile(r"ORCA TERMINATED NORMALLY")
IMAG_RE = re.compile(r"imaginary mode", re.IGNORECASE)

# fixed convention, matching extract_chairs.py
CARB = {"g-_g+": "gg", "g+_t": "gt", "t_g-": "tg"}


def read_xyz(path):
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    body = lines[2:2 + n]
    syms = [l.split()[0] for l in body]
    crd = np.array([[float(x) for x in l.split()[1:4]] for l in body])
    return syms, crd


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rundir", default="run_wb")
    ap.add_argument("--joblist", default="wb_inp/joblist.txt")
    ap.add_argument("-T", "--temperature", type=float, default=298.15,
                    help="Boltzmann temperature in K; match the NMR experiment "
                         "(default 298.15)")
    ap.add_argument("--dedupe-tol", type=float, default=0.02,
                    help="kcal/mol; structures closer than this AND identically "
                         "classified are the same minimum (default 0.02)")
    ap.add_argument("--pucker-cutoff", type=float, default=45.0)
    ap.add_argument("--csv", default="populations.csv")
    args = ap.parse_args()

    RT = R_KCAL * args.temperature
    names = [l.strip() for l in open(args.joblist) if l.strip()]

    rows, skipped = [], []
    atoms = ring = None
    for name in names:
        out = os.path.join(args.rundir, name, name + ".out")
        xyz = os.path.join(args.rundir, name, name + ".xyz")
        if not (os.path.isfile(out) and os.path.isfile(xyz)):
            skipped.append((name, "missing output or xyz"))
            continue
        text = open(out, errors="ignore").read()
        if not DONE_RE.search(text):
            skipped.append((name, "did not terminate normally"))
            continue
        if IMAG_RE.search(text):
            skipped.append((name, "imaginary frequency"))
            continue
        hits = GIBBS_RE.findall(text)
        if not hits:
            skipped.append((name, "no Gibbs free energy found"))
            continue
        energy = float(hits[-1])

        syms, crd = read_xyz(xyz)
        if atoms is None:
            atoms = find_atoms(syms, crd)
            ring = atoms["ring"]
            print("detected: " + "  ".join(
                f"{k}={syms[atoms[k]]}{atoms[k]}"
                for k in ("X5", "C5", "C6", "O6", "C4", "NH")
                if atoms.get(k) is not None))

        w1 = dihedral(crd[atoms["X5"]], crd[atoms["C5"]],
                      crd[atoms["C6"]], crd[atoms["O6"]])
        rot = rotamer_letter(w1)
        if atoms["C4"] is not None:
            w2 = dihedral(crd[atoms["C4"]], crd[atoms["C5"]],
                          crd[atoms["C6"]], crd[atoms["O6"]])
            rot += "_" + rotamer_letter(w2)
        rot = CARB.get(rot, rot)

        _Q, theta, _phi = cremer_pople(crd[ring])
        pk = (pucker_label(theta)
              if theta <= args.pucker_cutoff or theta >= 180 - args.pucker_cutoff
              else "boat/twist")
        nh, nh_ang = (nh_orientation(crd, ring, atoms["X5"], atoms["NH"])
                      if atoms.get("NH") is not None else ("n/a", float("nan")))

        rows.append({"name": name, "energy": energy, "rotamer": rot,
                     "pucker": pk, "nh": nh, "w1": w1, "theta": theta,
                     "nh_ang": nh_ang,
                     "started_as": name.split("_conf_")[0]})

    if not rows:
        sys.exit("no usable results")

    # ---- did optimisation move a structure out of the cell it started in?
    migrated = []
    for r in rows:
        now = r["rotamer"] if r["nh"] == "n/a" else f"{r['rotamer']}_{r['nh']}"
        if r["started_as"] not in (now, r["rotamer"]):
            migrated.append((r["name"], r["started_as"], now))

    # ---- de-duplicate: same energy AND same classification
    rows.sort(key=lambda r: r["energy"])
    unique, dupes = [], []
    for r in rows:
        hit = None
        for u in unique:
            same = ((u["rotamer"], u["pucker"], u["nh"])
                    == (r["rotamer"], r["pucker"], r["nh"]))
            close = (abs(r["energy"] - u["energy"]) * HARTREE_TO_KCAL
                     < args.dedupe_tol)
            if same and close:
                hit = u
                break
        if hit:
            dupes.append((r["name"], hit["name"]))
        else:
            unique.append(r)

    emin = min(r["energy"] for r in unique)
    for r in unique:
        r["rel"] = (r["energy"] - emin) * HARTREE_TO_KCAL
        r["w"] = math.exp(-r["rel"] / RT)
    Z = sum(r["w"] for r in unique)
    for r in unique:
        r["pop"] = 100 * r["w"] / Z

    # ---------------------------------------------------------------- report
    print(f"\n{len(names)} jobs, {len(rows)} usable, {len(dupes)} duplicates "
          f"removed, {len(unique)} unique minima")
    print(f"T = {args.temperature} K   RT = {RT:.4f} kcal/mol")

    if skipped:
        print(f"\nskipped ({len(skipped)}):")
        for n, why in skipped[:12]:
            print(f"  {n:<34} {why}")
        if len(skipped) > 12:
            print(f"  ... and {len(skipped) - 12} more")

    if migrated:
        print(f"\nmigrated during optimisation ({len(migrated)}) -- "
              f"regrouped by final geometry:")
        for n, was, now in migrated[:12]:
            print(f"  {n:<34} {was} -> {now}")
        if len(migrated) > 12:
            print(f"  ... and {len(migrated) - 12} more")

    if dupes:
        print(f"\nduplicates collapsed ({len(dupes)}):")
        for a, b in dupes[:8]:
            print(f"  {a:<34} == {b}")
        if len(dupes) > 8:
            print(f"  ... and {len(dupes) - 8} more")

    groups = defaultdict(list)
    for r in unique:
        groups[r["rotamer"]].append(r)

    print("\npopulations by rotamer:")
    print(f"  {'rotamer':<10}{'n':>5}{'lowest':>9}{'G_eff':>9}{'pop':>9}")
    print("  " + "-" * 42)
    for key in sorted(groups, key=lambda k: -sum(r["w"] for r in groups[k])):
        g = groups[key]
        geff = -RT * math.log(sum(r["w"] for r in g))
        print(f"  {key:<10}{len(g):>5}{min(r['rel'] for r in g):>9.2f}"
              f"{geff:>9.2f}{sum(r['pop'] for r in g):>8.1f}%")

    if any(r["nh"] != "n/a" for r in unique):
        print("\nN-H orientation within each rotamer:")
        byrot = defaultdict(lambda: defaultdict(float))
        for r in unique:
            byrot[r["rotamer"]][r["nh"]] += r["pop"]
        print(f"  {'rotamer':<10}{'equatorial':>12}{'axial':>10}"
              f"{'eq fraction':>14}")
        for rot, d in sorted(byrot.items(), key=lambda t: -sum(t[1].values())):
            eq, ax = d.get("equatorial", 0.0), d.get("axial", 0.0)
            tot = eq + ax
            frac = f"{100 * eq / tot:.0f}%" if tot else "n/a"
            print(f"  {rot:<10}{eq:>11.1f}%{ax:>9.1f}%{frac:>14}")

    with open(args.csv, "w") as fh:
        fh.write("name,started_as,G_au,rel_kcal_mol,population_pct,"
                 "rotamer,pucker,nh,omega1,theta,nh_angle\n")
        for r in sorted(unique, key=lambda r: r["rel"]):
            fh.write(f"{r['name']},{r['started_as']},{r['energy']:.8f},"
                     f"{r['rel']:.4f},{r['pop']:.4f},{r['rotamer']},"
                     f"{r['pucker']},{r['nh']},{r['w1']:.2f},"
                     f"{r['theta']:.2f},{r['nh_ang']:.2f}\n")
    print(f"\nper-structure table: {os.path.abspath(args.csv)}")

    best = max(unique, key=lambda r: r["pop"])
    print(f"lowest structure: {best['name']}  ({best['pop']:.1f}%)")
    print(f"{sum(1 for r in unique if r['pop'] >= 1.0)} structure(s) at >=1%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
