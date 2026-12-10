#!/usr/bin/env python3
"""
extract_chairs.py -- extract the chair conformers from a GOAT/CREST ensemble.

Every structure of the requested pucker is kept. No energy cut, so the
screening method's ranking influences nothing downstream. Rotamer convention
gg = g-/g+, gt = g+/t, tg = t/g-, from omega_1 = X5-C5-C6-O6; printed at run
time, since the other literature convention swaps gt and tg.

Writes <rotamer>_<nh>_conf_NNN.xyz (NNN = index in the input ensemble),
joblist.txt, and selection.csv covering every input structure. Needs
classify_ensemble.py alongside it.

    extract_chairs.py ensemble.xyz [--pucker 4C1|1C4|chair|any]
"""

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from classify_ensemble import (read_ensemble, find_atoms, dihedral,
                                   cremer_pople, pucker_label, rotamer_letter,
                                   nh_orientation, HARTREE_TO_KCAL)
except ImportError:
    sys.exit("classify_ensemble.py must be in the same directory as this script")

# gg/gt/tg from the (omega_1, omega_2) letter pair
CARB = {"g-_g+": "gg", "g+_t": "gt", "t_g-": "tg"}

# a rotamer with fewer chairs than this cannot supply 20 conformers per basin
# downstream, so it is flagged here rather than discovered after the DFT runs
WARN_BELOW = 20


def classify(structs, atoms, ring, pucker_cutoff):
    """Attach rotamer / pucker / nh labels and relative energies."""
    emin = min(s["energy"] for s in structs)
    rows = []
    for k, s in enumerate(structs, start=1):
        c = s["coords"]
        w1 = dihedral(c[atoms["X5"]], c[atoms["C5"]],
                      c[atoms["C6"]], c[atoms["O6"]])
        rot = rotamer_letter(w1)
        if atoms["C4"] is not None:
            w2 = dihedral(c[atoms["C4"]], c[atoms["C5"]],
                          c[atoms["C6"]], c[atoms["O6"]])
            rot += "_" + rotamer_letter(w2)
        else:
            w2 = float("nan")

        if ring is not None:
            _Q, theta, _phi = cremer_pople(c[ring])
            pk = (pucker_label(theta)
                  if theta <= pucker_cutoff or theta >= 180 - pucker_cutoff
                  else "boat/twist")
        else:
            theta, pk = float("nan"), "n/a"

        if ring is not None and atoms.get("NH") is not None:
            nh, nh_ang = nh_orientation(c, ring, atoms["X5"], atoms["NH"])
        else:
            nh, nh_ang = "n/a", float("nan")

        rows.append({"rank": k, "name": f"conf_{k:03d}", "energy": s["energy"],
                     "rel": (s["energy"] - emin) * HARTREE_TO_KCAL,
                     "rotamer": rot, "pucker": pk, "nh": nh,
                     "w1": w1, "w2": w2, "theta": theta, "nh_ang": nh_ang,
                     "block": s["block"]})
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ensemble")
    ap.add_argument("-o", "--outdir", default="selected")
    ap.add_argument("--pucker", choices=["4C1", "1C4", "chair", "any"],
                    default="4C1",
                    help="which ring pucker to keep; 'chair' keeps both chair "
                         "forms, 'any' filters nothing (default: 4C1)")
    ap.add_argument("--pucker-cutoff", type=float, default=45.0,
                    help="Cremer-Pople theta within this many degrees of 0 or "
                         "180 counts as a chair; everything else is "
                         "boat/twist (default 45)")
    args = ap.parse_args()

    structs = read_ensemble(args.ensemble)
    syms = structs[0]["symbols"]
    atoms = find_atoms(syms, structs[0]["coords"])
    ring = atoms["ring"]
    if ring is None:
        sys.exit("could not identify the ring, so pucker cannot be assigned")
    print("detected: " + "  ".join(
        f"{k}={syms[atoms[k]]}{atoms[k]}"
        for k in ("X5", "C5", "C6", "O6", "C4", "NH")
        if atoms.get(k) is not None))
    print("convention: gg = g-/g+,  gt = g+/t,  tg = t/g-   "
          "(omega_1 = X5-C5-C6-O6)")

    rows = classify(structs, atoms, ring, args.pucker_cutoff)

    if args.pucker == "chair":
        kept = [r for r in rows if r["pucker"] in ("4C1", "1C4")]
    elif args.pucker in ("4C1", "1C4"):
        kept = [r for r in rows if r["pucker"] == args.pucker]
    else:
        kept = list(rows)
    if not kept:
        sys.exit(f"no structures with pucker {args.pucker!r}")

    census = defaultdict(int)
    for r in rows:
        census[r["pucker"]] += 1

    cells = defaultdict(list)
    for r in kept:
        rot = CARB.get(r["rotamer"], r["rotamer"])
        r["cell"] = f"{rot}_{r['nh']}".replace("/", "")
        cells[(rot, r["nh"])].append(r)

    kept.sort(key=lambda r: r["rel"])

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    names = []
    for r in kept:
        base = f"{r['cell']}_{r['name']}"
        with open(os.path.join(outdir, base + ".xyz"), "w") as fh:
            fh.write("\n".join(r["block"]) + "\n")
        names.append(base)

    with open(os.path.join(outdir, "joblist.txt"), "w") as fh:
        fh.write("".join(n + "\n" for n in names))

    keep_ids = {id(r) for r in kept}
    with open(os.path.join(outdir, "selection.csv"), "w") as fh:
        fh.write("rank,name,E_au,rel_kcal_mol,rotamer,pucker,nh,"
                 "omega1,theta,selected\n")
        for r in rows:
            fh.write(f"{r['rank']},{r['name']},{r['energy']:.8f},"
                     f"{r['rel']:.4f},{r['rotamer']},{r['pucker']},{r['nh']},"
                     f"{r['w1']:.2f},{r['theta']:.2f},"
                     f"{int(id(r) in keep_ids)}\n")

    # ---------------------------------------------------------------- report
    print(f"\n{len(structs)} structures in, {len(kept)} kept "
          f"(pucker = {args.pucker})\n")
    print("  pucker census of the full ensemble:")
    for pk in sorted(census):
        print(f"    {pk:<12s} {census[pk]:>5d}")

    print(f"\n  {'rotamer':<10s}{'N-H':<13s}{'kept':>6}"
          f"{'lowest':>9}{'highest':>9}")
    print("  " + "-" * 47)
    per_rot = defaultdict(int)
    for key in sorted(cells):
        m = sorted(cells[key], key=lambda r: r["rel"])
        per_rot[key[0]] += len(m)
        print(f"  {key[0]:<10s}{key[1]:<13s}{len(m):>6}"
              f"{m[0]['rel']:>9.2f}{m[-1]['rel']:>9.2f}")

    thin = {k: v for k, v in per_rot.items() if v < WARN_BELOW}
    if thin:
        print(f"\n  NOTE: rotamer(s) with fewer than {WARN_BELOW} structures: "
              + ", ".join(f"{k} ({v})" for k, v in sorted(thin.items())))
        print("  Not enough to supply 20 conformers per basin downstream. Widen")
        print("  the conformer search for these rather than proceeding thin.")

    print(f"\n  written to {outdir}/")
    print(f"  slurm array: --array=1-{len(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
