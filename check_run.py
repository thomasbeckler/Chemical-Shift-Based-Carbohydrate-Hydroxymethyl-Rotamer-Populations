#!/usr/bin/env python3
"""
check_run.py -- health check an ORCA Opt+Freq batch before it feeds a fit.

Run from the directory holding the compound folders. For each job it checks
four things, any of which silently removes a structure from the ensemble or,
worse, leaves a bad one in:

  terminated   ORCA finished rather than crashing or being killed
  converged    the geometry optimisation actually converged
  minimum      no imaginary vibrational modes -- a saddle point is not a
               conformer, and its thermal correction is meaningless
  xyz          the optimised geometry file exists, since that is what the
               downstream scripts read

    check_run.py
    check_run.py --rundir run_nmr2 --joblist nmr_inp/joblist.txt --freq-check no
"""

import argparse
import os
import re
import sys

DEFAULT_FOLDERS = ["."]   # the folder you are standing in
FREQ_RE = re.compile(r"^\s*\d+:\s+(-?\d+\.\d+)\s+cm\*\*-1")
# modes below this are real imaginary modes; nearer zero is numerical noise
IMAG_CUTOFF = -10.0


def shown(folder):
    """Print the folder's real name, not '.'."""
    return os.path.basename(os.path.abspath(folder)) or folder


def inspect(path, freq_check):
    """Return (terminated, converged, worst_imaginary_or_None, is_opt)."""
    try:
        with open(path, errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return False, False, None, False
    term = "ORCA TERMINATED NORMALLY" in text
    # a single point has no optimisation to converge, so only demand the
    # converged marker from jobs that actually ran one
    is_opt = "GEOMETRY OPTIMIZATION CYCLE" in text
    conv = (not is_opt) or ("THE OPTIMIZATION HAS CONVERGED" in text)
    worst = None
    if freq_check:
        for line in text.splitlines():
            m = FREQ_RE.match(line)
            if m:
                v = float(m.group(1))
                if v < IMAG_CUTOFF and (worst is None or v < worst):
                    worst = v
    return term, conv, worst, is_opt


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="*", default=DEFAULT_FOLDERS,
                    help="compound folders to check "
                         "(default: the current directory)")
    ap.add_argument("--rundir", default="run_wb")
    ap.add_argument("--joblist", default="wb_inp/joblist.txt")
    ap.add_argument("--freq-check", choices=["yes", "no"], default="yes",
                    help="look for imaginary modes (default yes; use 'no' for "
                         "single-point batches such as NMR)")
    ap.add_argument("--list", type=int, default=12,
                    help="how many bad jobs to name per category (default 12)")
    args = ap.parse_args()

    freq_check = args.freq_check == "yes"
    grand_bad = 0

    for folder in args.folders:
        jl = os.path.join(folder, args.joblist)
        if not os.path.isfile(jl):
            print(f"=== {shown(folder)}: no {args.joblist}\n")
            continue
        names = [l.strip() for l in open(jl) if l.strip()]

        no_out, no_term, no_conv, imag, no_xyz = [], [], [], [], []
        for n in names:
            d = os.path.join(folder, args.rundir, n)
            out = os.path.join(d, n + ".out")
            if not os.path.isfile(out):
                no_out.append(n)
                continue
            term, conv, worst, is_opt = inspect(out, freq_check)
            if not term:
                no_term.append(n)
            elif not conv:
                no_conv.append(n)
            if worst is not None:
                imag.append((n, worst))
            # only an optimisation writes a geometry; a single point does not
            if is_opt and not os.path.isfile(os.path.join(d, n + ".xyz")):
                no_xyz.append(n)

        ok = (len(names) - len(no_out) - len(no_term) - len(no_conv)
              - len(imag) - len(no_xyz))
        print(f"=== {shown(folder)}   {len(names)} jobs")
        print(f"    no output file      {len(no_out)}")
        print(f"    did not terminate   {len(no_term)}")
        print(f"    did not converge    {len(no_conv)}")
        if freq_check:
            print(f"    imaginary mode      {len(imag)}")
        print(f"    no .xyz written     {len(no_xyz)}")
        print(f"    clean (approx)      {max(ok, 0)}")

        for label, items in (("no output", no_out),
                             ("did not terminate", no_term),
                             ("did not converge", no_conv),
                             ("no .xyz", no_xyz)):
            if items:
                grand_bad += len(items)
                print(f"\n    {label}:")
                for n in items[:args.list]:
                    print(f"      {n}")
                if len(items) > args.list:
                    print(f"      ... and {len(items) - args.list} more")
        if imag:
            grand_bad += len(imag)
            print(f"\n    imaginary modes (most negative, cm-1):")
            for n, w in sorted(imag, key=lambda t: t[1])[:args.list]:
                print(f"      {w:9.1f}  {n}")
            if len(imag) > args.list:
                print(f"      ... and {len(imag) - args.list} more")
        print()

    if grand_bad == 0:
        print("all jobs clean")
    else:
        print(f"{grand_bad} job(s) need attention before the ensemble is used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
