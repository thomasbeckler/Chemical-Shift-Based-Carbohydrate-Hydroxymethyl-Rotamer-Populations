#!/usr/bin/env python3
"""
fit_shift_populations.py -- rotamer populations from experimental NMR shifts,
derived from Plazinski & Widmalm, J. Chem. Inf. Model. 2026, 66, 8361.

Basin-average shieldings (DFT Boltzmann weights, renormalised within each
basin) are combined at trial populations, converted by delta = sigma_ref -
sigma with sigma_ref refit analytically at every point, and the population
simplex is enumerated on a 0.2% grid. Both assignments of any reported CH2
pair are tested and the cheaper adopted.

Experimental file: "label nucleus delta" per line, '#' comments, 'H3+H4' for an
unresolved multiplet. Needs classify_ensemble.py alongside it; numpy only. Example
experimental file included.

    fit_shift_populations.py expt.txt --rundir run_wb --nmrdir run_nmr \\
        --pops populations_trim.csv
"""

import argparse
import csv
import itertools
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from classify_ensemble import find_atoms
except ImportError:
    sys.exit("classify_ensemble.py must be in the same directory as this script")

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}
SHIELD_RE = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+(-?\d+\.\d+)")


def read_xyz(path):
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    body = lines[2:2 + n]
    syms = [l.split()[0] for l in body]
    crd = np.array([[float(x) for x in l.split()[1:4]] for l in body])
    return syms, crd


def neighbours(syms, crd, i, only=None):
    out = []
    for j, sj in enumerate(syms):
        if j == i:
            continue
        if only and sj not in only:
            continue
        lim = 1.25 * (COV.get(syms[i], 0.7) + COV.get(sj, 0.7))
        if np.linalg.norm(crd[i] - crd[j]) < lim:
            out.append(j)
    return out


def h6_pro_r(crd, c6, o6, c5, h_first, h_second):
    """Which H6 is pro-R, from the geometry at C6. Returns "a", "b" or None.

    Priorities O6 > C5 > H(tested); R when (O6-C6).[(C5-C6)x(H-C6)] < 0. Sign
    verified against RDKit's CIP assignment for both enantiomers of
    C[C@H](O)[2H]. None means both protons gave the same handedness, which is
    impossible for a real tetrahedral C6 and means an index is wrong.
    """
    def is_r(h):
        return float(np.dot(crd[o6] - crd[c6],
                            np.cross(crd[c5] - crd[c6], crd[h] - crd[c6]))) < 0.0

    first_r, second_r = is_r(h_first), is_r(h_second)
    if first_r == second_r:
        return None
    return "a" if first_r else "b"


def map_labels(syms, crd):
    """{label: atom index} in sugar numbering, plus which H6 is pro-R."""
    a = find_atoms(syms, crd)
    ring = a["ring"]                       # traversal N -> C1 -> ... -> C5
    if ring is None or len(ring) != 6:
        sys.exit("could not identify a six-membered ring")

    lab = {}
    for k in range(1, 6):
        lab[f"C{k}"] = ring[k]
    lab["C6"] = a["C6"]

    for k in range(1, 7):
        hs = sorted(neighbours(syms, crd, lab[f"C{k}"], only={"H"}))
        if len(hs) == 1:
            lab[f"H{k}"] = hs[0]
        elif len(hs) == 2:
            lab[f"H{k}a"], lab[f"H{k}b"] = hs[0], hs[1]

    # a carbon substituent on C6 (the 6-C-methyl) is labelled C7; its hydrogens
    # are a TUPLE, since fast rotation makes the observable their average
    c7 = [j for j in neighbours(syms, crd, lab["C6"], only={"C"})
          if j != lab["C5"]]
    if len(c7) == 1:
        lab["C7"] = c7[0]
        h7 = tuple(sorted(neighbours(syms, crd, c7[0], only={"H"})))
        if h7:
            lab["H7"] = h7

    # H6a/H6b above are atom-index order, which carries no stereochemistry
    pro_r = None
    if "H6a" in lab and "H6b" in lab and a.get("O6") is not None:
        pro_r = h6_pro_r(crd, lab["C6"], a["O6"], lab["C5"],
                         lab["H6a"], lab["H6b"])
    return lab, a, pro_r


def resolve_label(lab, label):
    """Atom index for a label, or a tuple for 'H3+H4' (unresolved multiplet).

    Components are flattened so the intensity weighting stays right when one is
    itself degenerate: 'H7+H6' averages four atoms, (3*sigma_Me + sigma_H6)/4.
    """
    if "+" not in label:
        return lab.get(label)
    idx = []
    for part in (p.strip() for p in label.split("+")):
        if part not in lab:
            return None
        v = lab[part]
        idx.extend(v if isinstance(v, tuple) else [v])
    return tuple(idx)


def struct_sigma(s, idx):
    """Shielding for one label in one structure; tuples are averaged."""
    if isinstance(idx, tuple):
        return float(np.mean([s["sigma"].get(i, float("nan")) for i in idx]))
    return s["sigma"].get(idx, float("nan"))


def read_shieldings(path):
    """Parse CHEMICAL SHIELDING SUMMARY from an ORCA output, or None."""
    text = open(path, errors="ignore").read()
    if "ORCA TERMINATED NORMALLY" not in text:
        return None
    idx = text.rfind("CHEMICAL SHIELDING SUMMARY")
    if idx < 0:
        return None
    out = {}
    for line in text[idx:].splitlines():
        m = SHIELD_RE.match(line)
        if m:
            out[int(m.group(1))] = float(m.group(3))
        elif out and line.strip().startswith("---") and len(out) > 2:
            break
    return out or None


def read_expt(path):
    rows = []
    for raw in open(path):
        raw = raw.split("#")[0].strip()
        if not raw:
            continue
        parts = [p for p in re.split(r"[,\s]+", raw) if p]
        if len(parts) < 3:
            sys.exit(f"cannot parse experimental line: {raw!r}")
        rows.append({"label": parts[0], "nucleus": parts[1],
                     "delta": float(parts[2])})
    if not rows:
        sys.exit("no experimental shifts read")
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("expt", help="experimental shift table")
    ap.add_argument("--pops", default="populations_trim.csv")
    ap.add_argument("--rundir", default="run_wb",
                    help="directory holding the optimised geometries")
    ap.add_argument("--nmrdir", default="run_nmr",
                    help="directory holding the NMR outputs")
    ap.add_argument("--suffix", default="_nmr",
                    help="suffix make_nmr_inputs.py appended (default _nmr)")
    ap.add_argument("--exclude", default="",
                    help="comma-separated labels to drop from the fit")
    ap.add_argument("--step", type=float, default=0.002,
                    help="population grid spacing (default 0.002 = 0.2%%)")
    ap.add_argument("--assign", default="",
                    help="FIX a CH2 assignment rather than letting the fit "
                         "choose, e.g. --assign H6a=pro-R. Accepts "
                         "as-given/swapped, or pro-R/pro-S for H6.")
    ap.add_argument("--csv", default="shift_fit.csv")
    args = ap.parse_args()

    drop = {x.strip() for x in args.exclude.split(",") if x.strip()}
    expt = [e for e in read_expt(args.expt) if e["label"] not in drop]
    nuclei = sorted({e["nucleus"] for e in expt})

    pops = list(csv.DictReader(open(args.pops)))
    if not pops:
        sys.exit("no rows in " + args.pops)

    lab = None
    h6_pro_r_side = None
    per_struct, missing = [], []
    for r in pops:
        name = r["name"]
        job = name + args.suffix
        out = os.path.join(args.nmrdir, job, job + ".out")
        xyz = os.path.join(args.rundir, name, name + ".xyz")
        if not (os.path.isfile(out) and os.path.isfile(xyz)):
            missing.append(name)
            continue
        sh = read_shieldings(out)
        if sh is None:
            missing.append(name)
            continue
        syms, crd = read_xyz(xyz)
        if lab is None:
            lab, _atoms, h6_pro_r_side = map_labels(syms, crd)
            print("atom mapping (0-based):")
            for k in sorted(lab, key=lambda s: (s[0], s)):
                v = lab[k]
                if isinstance(v, tuple):
                    print(f"  {k:<5} = " + " + ".join(f"{syms[i]}{i}" for i in v)
                          + "   (averaged)")
                else:
                    print(f"  {k:<5} = {syms[v]}{v}")
            print("\nH6 prochirality from the geometry at C6 (CIP, O6 > C5 > H):")
            if "H6a" not in lab or "H6b" not in lab:
                print("  not applicable -- C6 is a substituted centre, not a "
                      "prochiral CH2")
            elif h6_pro_r_side is None:
                print("  INDETERMINATE -- both H6 gave the same handedness, so "
                      "an atom index is wrong")
            else:
                r_lab = "H6" + h6_pro_r_side
                s_lab = "H6b" if h6_pro_r_side == "a" else "H6a"
                print(f"  calculated {r_lab} (atom {lab[r_lab]}) is pro-R, "
                      f"{s_lab} (atom {lab[s_lab]}) is pro-S")
                print("  (the a/b letters above are atom-index order, not "
                      "stereochemistry)")
            print()
        per_struct.append({"name": name, "rotamer": r["rotamer"],
                           "pop": float(r["population_pct"]), "sigma": sh})

    if not per_struct:
        sys.exit("no usable NMR outputs found")
    if missing:
        print(f"WARNING: {len(missing)} structure(s) without usable NMR output "
              f"({', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''})\n")

    covered = sum(s["pop"] for s in per_struct)
    print(f"{len(per_struct)} structures with shieldings, "
          f"{covered:.1f}% of the ensemble population\n")

    rotamers = sorted({s["rotamer"] for s in per_struct})
    if len(rotamers) != 3:
        print(f"NOTE: {len(rotamers)} rotamer group(s) present: {rotamers}\n")

    unknown = [e["label"] for e in expt
               if resolve_label(lab, e["label"]) is None]
    if unknown:
        print("ERROR: labels not present in this structure: "
              + ", ".join(unknown), file=sys.stderr)
        print("  available: "
              + ", ".join(sorted(lab, key=lambda s: (s[0], s))), file=sys.stderr)
        sys.exit(1)

    # inner average: basin-conditional, renormalised by the basin's own weight
    basin, dft_pop = {}, {}
    for rot in rotamers:
        g = [s for s in per_struct if s["rotamer"] == rot]
        w = sum(s["pop"] for s in g)
        dft_pop[rot] = w
        basin[rot] = {}
        for e in expt:
            i = resolve_label(lab, e["label"])
            basin[rot][e["label"]] = (
                sum(struct_sigma(s, i) * s["pop"] for s in g) / w
                if w > 0 else float("nan"))
    tot = sum(dft_pop.values())
    dft_pop = {k: 100 * v / tot for k, v in dft_pop.items()}

    print("basin-average shieldings (ppm); a rotamer is only resolvable if its")
    print("column differs from the others by more than the residual:\n")
    hdr = "".join(f"{r:>12s}" for r in rotamers)
    print(f"  {'label':<7}{hdr}{'spread':>10}")
    print("  " + "-" * (7 + 12 * len(rotamers) + 10))
    spreads = {}
    for e in expt:
        vals = [basin[rot][e["label"]] for rot in rotamers]
        spreads[e["label"]] = max(vals) - min(vals)
        print(f"  {e['label']:<7}" + "".join(f"{v:>12.2f}" for v in vals)
              + f"{spreads[e['label']]:>10.2f}")
    print()

    d_all = np.array([e["delta"] for e in expt])
    nt_all = [e["nucleus"] for e in expt]
    # scaling each residual by the experimental shift is what eq 4 does, and is
    # required: unscaled, the 13C residuals swamp the 1H ones
    wts = 1.0 / np.abs(d_all)

    def solve(A):
        """Exhaustive grid search of the simplex; (cost, pred, P, ref)."""
        best = None
        n = int(round(1.0 / args.step))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                P = np.array([i, j, n - i - j], dtype=float) / n
                sig = P @ A
                # sigma_ref: weighted least-squares optimum in closed form,
                # per nucleus type, recomputed at every trial population
                ref = {}
                for t in nuclei:
                    ks = [k for k in range(len(d_all)) if nt_all[k] == t]
                    ww = np.array([wts[k] ** 2 for k in ks])
                    vv = np.array([d_all[k] + sig[k] for k in ks])
                    ref[t] = float(np.sum(ww * vv) / np.sum(ww))
                pred = np.array([ref[nt_all[k]] - sig[k]
                                 for k in range(len(d_all))])
                cost = float(np.sqrt(np.mean((wts * (pred - d_all)) ** 2)))
                if best is None or cost < best[0]:
                    best = (cost, pred, P.copy(), dict(ref))
        return best

    # A CH2 reported as 'a'/'b' is ambiguous: the experimental letters are the
    # order they were written down, the calculated ones are atom-index order,
    # and neither is stereochemical. A mismatch shows up as two large
    # equal-and-opposite residuals that drag sigma_ref, so every pair is tested.
    # The printed margin exposes a marginal call.
    expt_labels = {e["label"] for e in expt}
    pairs = [(f"H{k}a", f"H{k}b") for k in (1, 2, 3, 4, 5, 6)
             if f"H{k}a" in expt_labels and f"H{k}b" in expt_labels]

    forced = {}          # pair index -> required flip
    if args.assign.strip():
        first = {a: i for i, (a, _) in enumerate(pairs)}
        for item in args.assign.split(","):
            item = item.strip()
            if not item or "=" not in item:
                sys.exit(f"cannot parse --assign {item!r}; expected LABEL=VALUE")
            lhs, rhs = (x.strip() for x in item.split("=", 1))
            key = rhs.lower().replace("_", "-")
            if lhs not in first:
                sys.exit(f"--assign {lhs}: not one of the reported pairs "
                         f"({', '.join(a for a, _ in pairs) or 'none'})")
            i = first[lhs]
            if key in ("as-given", "asgiven", "given", "direct"):
                forced[i] = False
            elif key in ("swapped", "swap"):
                forced[i] = True
            elif key in ("pro-r", "pror", "r", "pro-s", "pros", "s"):
                if lhs != "H6a":
                    sys.exit(f"--assign {lhs}={rhs}: pro-R/pro-S applies only "
                             f"to the H6 pair")
                if h6_pro_r_side not in ("a", "b"):
                    sys.exit("--assign with pro-R/pro-S needs the CIP result, "
                             "which was indeterminate for this structure")
                want_r = key in ("pro-r", "pror", "r")
                # calc H6a is pro-R -> no flip gives expt H6a = pro-R
                forced[i] = (want_r != (h6_pro_r_side == "a"))
            else:
                sys.exit(f"--assign {lhs}={rhs}: value not understood")

    def matrix(order, flips):
        swap = {}
        for (a_lab, b_lab), f in zip(pairs, flips):
            if f:
                swap[a_lab], swap[b_lab] = b_lab, a_lab
        lut = [swap.get(e["label"], e["label"]) for e in expt]
        return np.array([[basin[rot][l] for l in lut] for rot in order])

    def rms_by_nucleus(pred):
        return {t: float(np.sqrt(np.mean(
            [(pred[k] - d_all[k]) ** 2
             for k in range(len(expt)) if nt_all[k] == t])))
            for t in nuclei}

    # the H6 branch is named by the CIP result; other pairs plainly, since
    # their letters carry no stereochemistry
    def describe(flips):
        if not pairs:
            return "no reported CH2 pairs -- nothing to assign"
        bits = []
        for (a_lab, b_lab), f in zip(pairs, flips):
            if a_lab == "H6a" and h6_pro_r_side in ("a", "b"):
                direct = "pro-R" if h6_pro_r_side == "a" else "pro-S"
                swapped = "pro-S" if h6_pro_r_side == "a" else "pro-R"
                bits.append(f"expt H6a = {swapped if f else direct}")
            else:
                bits.append(f"{a_lab}<->{b_lab} "
                            + ("SWAPPED" if f else "as given"))
        return ";  ".join(bits)

    branches = (list(itertools.product([False, True], repeat=len(pairs)))
                if pairs else [()])
    tag_for = {b: describe(b) for b in branches}

    print("=" * 66)
    if pairs:
        print("ambiguous CH2 pairs: "
              + ", ".join(f"{a}/{b}" for a, b in pairs)
              + f"  ->  {len(branches)} assignment combinations tested")

    results = {}
    for swap in branches:
        tag = tag_for[swap]
        cost, pred, P, ref = solve(matrix(rotamers, swap))
        delta_pct = 100 * np.mean([abs(pred[k] - d_all[k]) / abs(d_all[k])
                                   for k in range(len(expt))])
        results[tag] = (cost, pred, P, ref, delta_pct)
        print(f"\nassignment: {tag}")
        print("  RMS by nucleus: " + "   ".join(
            f"{t} {v:.3f} ppm" for t, v in sorted(rms_by_nucleus(pred).items())))
        print(f"  mean |rel| dev: {delta_pct:.2f}%   (the paper's Delta)")
        print("  fitted populations:")
        for rot, p in zip(rotamers, P):
            flag = "  <-- at boundary" if p < 1e-9 or p > 1 - 1e-9 else ""
            print(f"    {rot:<6} {100*p:5.1f}%     "
                  f"(DFT: {dft_pop[rot]:5.1f}%){flag}")

    flips_for = {v: k for k, v in tag_for.items()}
    cheapest = min(results, key=lambda t: results[t][0])
    if forced:
        ok = [t for t in results
              if all(flips_for[t][i] == f for i, f in forced.items())]
        best_tag = min(ok, key=lambda t: results[t][0])
    else:
        best_tag = cheapest
    rms, pred, P, ref, delta_pct = results[best_tag]
    best_flips = flips_for[best_tag]

    print("\n" + "=" * 66)
    if forced:
        print(f"ASSIGNMENT FIXED BY --assign: {best_tag}   cost {rms:.4f}")
        if best_tag != cheapest:
            gap = (rms - results[cheapest][0]) / results[cheapest][0]
            print(f"  NOTE: the cost preferred '{cheapest}' "
                  f"({results[cheapest][0]:.4f}, {100*gap:.0f}% lower). "
                  f"Overriding is right when the assignment is known\n"
                  f"  independently, but the disagreement means a systematic "
                  f"shielding error exceeds the H6 signal -- report both.")
        else:
            print("  (the cost independently prefers the same one)")
    elif len(results) == 1:
        print(f"only one assignment possible (cost {rms:.4f})")
    else:
        print(f"best assignment: {best_tag}   cost {rms:.4f}")
        print("\n  margin per pair (flip that pair alone, keep the rest):")
        for i, (a_lab, b_lab) in enumerate(pairs):
            alt = list(best_flips)
            alt[i] = not alt[i]
            c_alt = results[tag_for[tuple(alt)]][0]
            gap = (c_alt - rms) / rms if rms > 0 else 0.0
            print(f"    {a_lab}/{b_lab:<5} flipping costs {100*gap:+6.1f}%"
                  f"   {'decisive' if gap >= 0.10 else 'MARGINAL'}")
        print("  larger basin spread per pair: " + ";  ".join(
            f"{a}/{b}: {max(spreads.get(a, 0), spreads.get(b, 0)):.2f} ppm"
            for a, b in pairs))
        print("  A small spread means the pair is assigned by the shielding")
        print("  difference between its protons, not by the populations.")

    print("\nsigma_ref: " + "  ".join(f"{k} {v:.2f}" for k, v in ref.items()))
    print("\nper-observable agreement (best assignment):")
    print(f"  {'label':<6}{'nuc':<6}{'expt':>9}{'calc':>9}{'diff':>9}")
    print("  " + "-" * 39)
    for k, e in enumerate(expt):
        print(f"  {e['label']:<6}{e['nucleus']:<6}{e['delta']:>9.2f}"
              f"{pred[k]:>9.2f}{pred[k]-e['delta']:>9.2f}")
    npar = 2 + len(nuclei)
    print(f"\n{len(expt)} observables, {npar} fitted parameters "
          f"(2 populations + {len(nuclei)} sigma_ref), "
          f"overdetermined by {len(expt) - npar}")

    with open(args.csv, "w") as fh:
        fh.write("label,nucleus,delta_expt,delta_calc,diff\n")
        for k, e in enumerate(expt):
            fh.write(f"{e['label']},{e['nucleus']},{e['delta']:.3f},"
                     f"{pred[k]:.3f},{pred[k]-e['delta']:.3f}\n")
        fh.write("\nrotamer,fitted_pct,dft_pct\n")
        for rot, p in zip(rotamers, P):
            fh.write(f"{rot},{100*p:.2f},{dft_pop[rot]:.2f}\n")
    print(f"\nwritten: {os.path.abspath(args.csv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
