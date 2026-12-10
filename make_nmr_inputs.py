#!/usr/bin/env python3
"""
make_nmr_inputs.py -- ORCA GIAO shielding inputs from optimised geometries.

Takes the CSV written by basin_trim.py, reads each structure's geometry from
<rundir>/<name>/<name>.xyz, and writes one NMR single point per structure with
the coordinates inline, tagged _nmr. The CSV is already the selection, so
nothing is filtered again here by default.

    make_nmr_inputs.py populations_trim.csv --rundir run_wb -o nmr_inp
    make_nmr_inputs.py populations_trim.csv --rundir run_wb -q 1   # cation
"""

import argparse
import csv
import os
import sys


def read_xyz_body(path):
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    return "\n".join(lines[2:2 + n])


def write_input(path, keywords, solvent, nprocs, maxcore, charge, mult, body):
    with open(path, "w") as fh:
        fh.write(f"! {keywords}")
        if solvent:
            fh.write(f" {solvent}")
        fh.write("\n")
        fh.write(f"%pal nprocs {nprocs} end\n")
        fh.write(f"%maxcore {maxcore}\n\n")
        fh.write(f"* xyz {charge} {mult}\n{body}\n*\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="populations*.csv from analyze_conformers.py")
    ap.add_argument("--rundir", default="run")
    ap.add_argument("-o", "--outdir", default="nmr_inp")
    ap.add_argument("--min-pop", type=float, default=0.0,
                    help="skip structures below this population %%. Default 0.0: "
                         "the input CSV is already the selection, so filtering "
                         "again here silently discards part of it.")
    ap.add_argument("-f", "--method", default="WB97X-D4 6-31+G(d,p) NMR TightSCF",
                    help="ORCA keyword line (default matches Plazinski/Widmalm)")
    ap.add_argument("-c", "--solvent", default="CPCM(water)")
    ap.add_argument("-q", "--charge", type=int, default=0)
    ap.add_argument("-u", "--mult", type=int, default=1)
    ap.add_argument("-p", "--nprocs", type=int, default=8)
    ap.add_argument("-M", "--maxcore", type=int, default=3000)
    args = ap.parse_args()

    if "NMR" not in args.method.upper().split():
        print("WARNING: no NMR keyword in the method line -- ORCA will not "
              "compute shieldings.", file=sys.stderr)

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    names = []

    if args.csv:
        rows = list(csv.DictReader(open(args.csv)))
        if not rows:
            sys.exit("no rows in " + args.csv)
        kept = [r for r in rows if float(r["population_pct"]) >= args.min_pop]
        if not kept:
            sys.exit(f"no structure reaches {args.min_pop}% population")

        covered = sum(float(r["population_pct"]) for r in kept)
        missing = []
        for r in kept:
            name = r["name"]
            xyz = os.path.join(args.rundir, name, name + ".xyz")
            if not os.path.isfile(xyz):
                missing.append(name)
                continue
            base = f"{name}_nmr"
            write_input(os.path.join(outdir, base + ".inp"), args.method,
                        args.solvent, args.nprocs, args.maxcore,
                        args.charge, args.mult, read_xyz_body(xyz))
            names.append(base)

        if missing:
            print(f"WARNING: {len(missing)} structure(s) had no .xyz under "
                  f"{args.rundir}: {', '.join(missing[:5])}", file=sys.stderr)

        print(f"{len(rows)} structures in {args.csv}")
        print(f"{len(names)} written at >= {args.min_pop}% population, "
              f"covering {covered:.1f}% of the ensemble")
        if covered < 95:
            print(f"  NOTE: these structures carry {covered:.1f}% of the full "
                  f"ensemble population.\n        Raise --cover in "
                  f"basin_trim.py if you want tighter averaging.")


    with open(os.path.join(outdir, "joblist.txt"), "w") as fh:
        fh.write("\n".join(names) + "\n")

    print(f"\nwritten to {outdir}/")
    print(f"slurm array: --array=1-{len(names)}")
    print(f"\nkeywords: ! {args.method} {args.solvent}")
    print(f"charge {args.charge}, multiplicity {args.mult}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
