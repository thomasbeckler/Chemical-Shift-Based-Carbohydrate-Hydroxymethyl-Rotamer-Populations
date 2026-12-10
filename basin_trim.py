#!/usr/bin/env python3
"""
basin_trim.py -- choose which conformers of each rotamer basin get shielding
calculations, and verify they have them.

Selection is by COVERAGE of each basin's own Boltzmann weight (--cover 0.95),
not by a fixed count. A fixed count oversamples a peaked basin and undersamples
a flat one; the fraction of basin weight sampled is what sets how reliable that
basin's limiting values are. Counts need not match between basins, coverage
should. Non-4C1 conformers are discarded first.

Run from the directory holding the compound folders. Per folder it writes
basin_names.txt, missing_nmr.txt and populations_trim.csv -- the last is what
you pass to fit_shift_populations.py as --pops. Basin weights renormalise from
the rows present, so nothing needs renormalising by hand.

    basin_trim.py --cover 0.95
    basin_trim.py --folders 6R --nmrdir run_nmr --cover 0.95
"""

import argparse
import collections
import csv
import os
import sys

DEFAULT_FOLDERS = ["."]   # the folder you are standing in
SHIELD_MARKER = "CHEMICAL SHIELDING SUMMARY"


def shown(folder):
    """Print the folder's real name, not '.'."""
    return os.path.basename(os.path.abspath(folder)) or folder


def usable(path):
    """True only if the output carries the section the fit reads."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, errors="ignore") as fh:
            return SHIELD_MARKER in fh.read()
    except OSError:
        return False


def do_folder(folder, args):
    pops = os.path.join(folder, args.pops)
    if not os.path.isfile(pops):
        print("=== %s\n    no %s, skipped\n" % (shown(folder), args.pops))
        return None

    with open(pops) as fh:
        rd = csv.DictReader(fh)
        fields = rd.fieldnames
        rows = list(rd)
    if not rows:
        print("=== %s\n    %s is empty, skipped\n" % (shown(folder), args.pops))
        return None

    by_name = {r["name"]: r for r in rows}
    print("=== %s   (%d conformers in %s)" % (shown(folder), len(rows), args.pops))

    # ---------------------------------------------------------------- pucker
    census = collections.Counter(r.get("pucker", "?") for r in rows)
    print("    pucker census: %s" % dict(census))
    if args.pucker.lower() == "any":
        kept = list(rows)
    else:
        allowed = {p.strip() for p in args.pucker.split(",")}
        kept = [r for r in rows if r.get("pucker") in allowed]
        n_drop = len(rows) - len(kept)
        w_drop = sum(float(r["population_pct"]) for r in rows if r not in kept)
        print("    excluded pucker not in {%s}: %d conformer(s), %.3f%% of weight"
              % (", ".join(sorted(allowed)), n_drop, w_drop))
    if not kept:
        print("    nothing left after the pucker filter, skipped\n")
        return None

    # ------------------------------------------------------------ selection
    basins = collections.defaultdict(list)
    for r in kept:
        basins[r["rotamer"]].append(r)

    selected, missing, short, capped, flat = [], [], [], [], []
    for rot in sorted(basins):
        g = sorted(basins[rot], key=lambda r: -float(r["population_pct"]))
        wall = sum(float(r["population_pct"]) for r in g)

        if args.cover is not None:
            # smallest set of highest-population members reaching the target
            # fraction of THIS basin's weight
            need, acc, k = args.cover * wall, 0.0, 0
            for r in g:
                acc += float(r["population_pct"])
                k += 1
                if acc >= need:
                    break
            if k >= args.flat_warn:
                flat.append((rot, k, len(g)))
            if args.max_n is not None and k > args.max_n:
                capped.append((rot, k))
                k = args.max_n
            top = g[:k]
            if acc < need and len(g) == k:
                short.append((rot, len(g)))
        else:
            top = g[:args.n]
            if len(top) < args.n:
                short.append((rot, len(top)))

        selected += top
        w = sum(float(r["population_pct"]) for r in top)
        miss = [r for r in top
                if not usable(os.path.join(folder, args.nmrdir,
                                           r["name"] + args.suffix,
                                           r["name"] + args.suffix + ".out"))]
        missing += miss
        print("    %-4s top %2d of %2d   keeps %6.2f of %6.2f%% "
              "(%5.1f%% of basin)   need %d" %
              (rot, len(top), len(g), w, wall,
               100.0 * w / wall if wall else 0.0, len(miss)))

    for rot, k in capped:
        print("    *** %s needed %d structures to reach %.0f%% but was capped "
              "at %d -- this basin is now less well covered than the others"
              % (rot, k, 100 * args.cover, args.max_n))
    for rot, k, tot in flat:
        print("    NOTE: %s needed %d of its %d conformers to reach %.0f%%. A "
              "flat basin is where the\n          conformer search is most "
              "likely to have missed members, so this coverage is\n          "
              "%.0f%% of what was FOUND, not of what exists."
              % (rot, k, tot, 100 * args.cover, 100 * args.cover))

    for rot, have in short:
        print("    *** %s has only %d conformer(s) after filtering, "
              "cannot reach %d" % (rot, have, args.n))

    # ---------------------------------------------------------------- output
    def write_names(fn, sel):
        with open(os.path.join(folder, fn), "w") as fh:
            fh.write("".join(r["name"] + "\n" for r in sel))

    write_names(args.names_file, selected)
    write_names(args.missing_file, missing)

    out_csv = os.path.join(folder, args.out)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in selected:
            w.writerow(by_name[r["name"]])

    n_ok = len(selected) - len(missing)
    ok_rows = [r for r in selected if r not in missing]
    print("    usable shieldings: %d/%d" % (n_ok, len(selected)))
    print("    per basin (usable): %s"
          % dict(collections.Counter(r["rotamer"] for r in ok_rows)))
    if missing:
        print("    STILL MISSING (%d):" % len(missing))
        for r in missing:
            print("       %-34s %-4s %8s%%"
                  % (r["name"], r["rotamer"], r["population_pct"]))
    print("    wrote %s, %s, %s\n"
          % (args.names_file, args.missing_file, args.out))
    return {"folder": folder, "selected": len(selected),
            "missing": len(missing), "short": short}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="*", default=DEFAULT_FOLDERS,
                    help="compound folders to process "
                         "(default: the current directory)")
    ap.add_argument("-n", type=int, default=20,
                    help="fixed number of conformers per basin (default 20); "
                         "ignored when --cover is given")
    ap.add_argument("--cover", type=float, default=None,
                    help="instead of a fixed count, keep the smallest set of "
                         "highest-population conformers reaching this fraction "
                         "of EACH basin's own Boltzmann weight, e.g. 0.95. "
                         "This is the criterion that actually matters: a fixed "
                         "count covers less of a basin the more members it has.")
    ap.add_argument("--max-n", type=int, default=None,
                    help="optional cap on conformers per basin when --cover is "
                         "used. Off by default: a cap that binds leaves one "
                         "basin less well covered than the rest, which is the "
                         "asymmetry --cover exists to remove. Use it only to "
                         "bound compute, knowingly.")
    ap.add_argument("--flat-warn", type=int, default=30,
                    help="note basins needing more than this many conformers "
                         "to reach --cover (default 30)")
    ap.add_argument("--pucker", default="4C1",
                    help="comma-separated pucker labels to KEEP, or 'any' to "
                         "disable the filter (default 4C1)")
    ap.add_argument("--nmrdir", default="run_nmr2",
                    help="shielding output directory inside each folder "
                         "(default run_nmr2)")
    ap.add_argument("--suffix", default="_nmr",
                    help="suffix make_nmr_inputs.py appended to the job names "
                         "(default _nmr)")
    ap.add_argument("--pops", default="populations_wb.csv",
                    help="input populations CSV (default populations_wb.csv)")
    ap.add_argument("--out", default="populations_trim.csv",
                    help="filtered CSV to write (default populations_trim.csv)")
    ap.add_argument("--names-file", default="basin_names.txt")
    ap.add_argument("--missing-file", default="missing_nmr.txt")
    args = ap.parse_args()

    results = [r for r in (do_folder(f, args) for f in args.folders) if r]
    if not results:
        sys.exit("no folders processed -- run this from the directory that "
                 "CONTAINS the compound folders")

    print("summary")
    print("  %-22s %9s %9s" % ("folder", "selected", "missing"))
    for r in results:
        print("  %-22s %9d %9d"
              % (shown(r["folder"]), r["selected"], r["missing"]))
    tot = sum(r["missing"] for r in results)
    if tot:
        print("\n%d shielding calculation(s) still needed. For each folder:" % tot)
        print("  python3 -c \"import csv;"
              "names=set(open('missing_nmr.txt').read().split());"
              "rows=list(csv.DictReader(open('populations_wb.csv')));"
              "fh=open('populations_missing.csv','w',newline='');"
              "w=csv.DictWriter(fh,fieldnames=list(rows[0].keys()));"
              "w.writeheader();"
              "[w.writerow(r) for r in rows if r['name'] in names]\"")
        print("  python3 make_nmr_inputs.py populations_missing.csv "
              "--rundir run_wb -o nmr_inp --min-pop 0.0")
    else:
        print("\nall selected conformers have usable shieldings. "
              "Pass --pops %s to fit_shift_populations.py." % args.out)
    if any(r["short"] for r in results):
        print("\nNOTE: at least one basin could not reach %d conformers. "
              "Those compounds need a wider conformer search, not more "
              "shieldings." % args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
