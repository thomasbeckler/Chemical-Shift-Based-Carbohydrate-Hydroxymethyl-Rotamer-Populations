#!/usr/bin/env python3
"""
classify_ensemble.py -- geometry helpers shared by the pipeline: ring and atom
detection, torsions, Cremer-Pople pucker, ensemble reading. Imported, not run.

Written for iminosugars, where the ring position analogous to O5 is a nitrogen,
so the defining torsion is N5-C5-C6-O6. The heteroatom is detected
automatically; N or O both work.

    omega_1 = X5-C5-C6-O6  -> first letter    g+ = +60+/-60, g- = -60+/-60,
    omega_2 = C4-C5-C6-O6  -> second letter   t = 180+/-60

The literature has two conventions and they swap gt and tg, so both torsions
are returned. Cremer-Pople theta near 0 is 4C1 and near 180 is 1C4, which
depends on traversing the ring X5 -> C1 -> ... -> C5 -- verify against one
structure you know. Bonds from covalent radii; numpy only.
"""

import math
import re
import sys

import numpy as np

HARTREE_TO_KCAL = 627.5094740631
RT = 0.0019872041 * 298.15


# ---------------------------------------------------------------- geometry

def dihedral(p0, p1, p2, p3):
    """Signed dihedral in degrees, IUPAC convention."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return math.degrees(math.atan2(y, x))


def cremer_pople(coords):
    """Cremer-Pople puckering for a 6-membered ring. Returns (Q, theta, phi) in A/deg.

    coords must be the ring atoms in bonded order.
    """
    N = len(coords)
    if N != 6:
        return None
    c = coords - coords.mean(axis=0)
    j = np.arange(N)
    R1 = (c * np.sin(2 * np.pi * j / N)[:, None]).sum(axis=0)
    R2 = (c * np.cos(2 * np.pi * j / N)[:, None]).sum(axis=0)
    n = np.cross(R1, R2)
    n /= np.linalg.norm(n)
    z = c @ n

    q2cos = math.sqrt(2.0 / N) * (z * np.cos(4 * np.pi * j / N)).sum()
    q2sin = -math.sqrt(2.0 / N) * (z * np.sin(4 * np.pi * j / N)).sum()
    q3 = (z * (-1.0) ** j).sum() / math.sqrt(N)

    q2 = math.hypot(q2cos, q2sin)
    Q = math.hypot(q2, q3)
    theta = math.degrees(math.atan2(q2, q3))
    phi = math.degrees(math.atan2(q2sin, q2cos)) % 360.0
    return Q, theta, phi


def pucker_label(theta):
    if theta <= 45:
        return "4C1"
    if theta >= 135:
        return "1C4"
    return "boat/twist"



def nh_orientation(coords, ring_idx, n_idx, h_idx):
    """Angle between the N-H vector and the ring normal; small = axial."""
    pts = coords[ring_idx]
    centred = pts - pts.mean(axis=0)
    normal = np.linalg.svd(centred)[2][-1]
    nh = coords[h_idx] - coords[n_idx]
    nh = nh / np.linalg.norm(nh)
    ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(nh, normal))))))
    return ("axial" if ang < 45 else "equatorial"), ang


def rotamer_letter(angle):
    """g+ / g- / t from a torsion in degrees."""
    a = (angle + 180) % 360 - 180
    if -120 <= a < 0:
        return "g-"
    if 0 <= a <= 120:
        return "g+"
    return "t"


# ---------------------------------------------------------------- topology

# Covalent radii in Angstrom (Cordero et al. 2008), enough for organics.
COVALENT = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
            "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39}


def adjacency(symbols, coords, tol=1.25):
    """Bonds from covalent radii: bonded if d < tol * (r_i + r_j)."""
    n = len(symbols)
    radii = np.array([COVALENT.get(s.capitalize(), 0.77) for s in symbols])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    cutoff = tol * (radii[:, None] + radii[None, :])
    adj = (d < cutoff) & ~np.eye(n, dtype=bool)
    return {i: sorted(np.where(adj[i])[0].tolist()) for i in range(n)}


def find_rings(adj, size=6):
    """All simple cycles of the given size, as ordered index lists."""
    rings, seen = [], set()
    for start in adj:
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if len(path) == size:
                if start in adj[node]:
                    key = frozenset(path)
                    if key not in seen:
                        seen.add(key)
                        rings.append(list(path))
                continue
            for nb in adj[node]:
                if nb in path or nb < start:
                    continue
                stack.append((nb, path + [nb]))
    return rings


def canonical_ring(adj, ring, x5, c5):
    """Order the ring as X5 -> C1 -> C2 -> C3 -> C4 -> C5.

    Cremer-Pople theta depends on traversal direction, so 4C1 vs 1C4 is only
    meaningful with a fixed convention. Starting at the ring heteroatom and
    walking AWAY from C5 reproduces the standard carbohydrate numbering.
    """
    ring_set = set(ring)
    first = [i for i in adj[x5] if i in ring_set and i != c5]
    if not first:
        return ring
    ordered = [x5, first[0]]
    while len(ordered) < len(ring):
        nxt = [i for i in adj[ordered[-1]]
               if i in ring_set and i not in ordered]
        if not nxt:
            break
        ordered.append(nxt[0])
    return ordered if len(ordered) == len(ring) else ring


def find_atoms(symbols, coords):
    """Locate ring X5 (N or O), C5, C6, O6, C4 and the ring N-H hydrogen."""
    adj = adjacency(symbols, coords)
    rings = find_rings(adj, 6)
    if not rings:
        sys.exit("no six-membered ring found; pass --indices explicitly")

    for ring in rings:
        het = [i for i in ring if symbols[i] in ("N", "O")]
        if not het:
            continue
        for c5 in ring:
            if symbols[c5] != "C":
                continue
            x5 = [i for i in adj[c5] if i in het]
            if not x5:
                continue
            for nb in adj[c5]:
                if nb in ring or symbols[nb] != "C":
                    continue
                o6 = [j for j in adj[nb] if symbols[j] == "O"]
                if not o6:
                    continue
                c4 = [i for i in adj[c5] if i in ring and i != x5[0]]
                nh = None
                if symbols[x5[0]] == "N":
                    hs = [j for j in adj[x5[0]] if symbols[j] == "H"]
                    nh = hs[0] if len(hs) == 1 else None
                ring = canonical_ring(adj, ring, x5[0], c5)
                return {"ring": ring, "X5": x5[0], "C5": c5, "C6": nb,
                        "O6": o6[0], "C4": c4[0] if c4 else None, "NH": nh}
    sys.exit("could not identify the exocyclic hydroxymethyl; pass --indices")


# ---------------------------------------------------------------- ensemble

def read_ensemble(path):
    lines = open(path).read().splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        m = re.search(r"-?\d+\.\d+", lines[i + 1])
        energy = float(m.group()) if m else None
        block = lines[i:i + n + 2]
        coords = np.array([[float(x) for x in ln.split()[1:4]]
                           for ln in block[2:]])
        symbols = [ln.split()[0] for ln in block[2:]]
        out.append({"energy": energy, "coords": coords,
                    "symbols": symbols, "block": block})
        i += n + 2
    if not out:
        sys.exit(f"{path}: no structures found")
    return out
