#!/bin/bash
# make_inputs.sh -- ORCA Opt+Freq inputs with coordinates inline, one per
# structure listed in selected/joblist.txt. Writes wb_inp/<name>_wb.inp.
#
#   -q CHARGE   total charge (default 0; use 1 for the ammonium)
#   -u MULT     spin multiplicity (default 1)
#   -f METHOD   functional + basis, WITHOUT the solvation keyword.
#               Defaults to the production level; override only for a
#               deliberate sensitivity test.
#
# WB97X-D4 has dispersion built in -- never add a separate D4/D3BJ keyword.
# B3LYP does need an explicit D4.

set -u

METHOD="WB97X-D4 6-31+G(d,p) TightSCF"
SOLVENT="CPCM(water)"
TAG="wb"
OUTDIR="wb_inp"
JOBLIST="selected/joblist.txt"
NPROCS=8
MAXCORE=3500
CHARGE=0
MULT=1

while getopts "q:u:f:h" opt; do
  case $opt in
    q) CHARGE="$OPTARG" ;;
    u) MULT="$OPTARG" ;;
    f) METHOD="$OPTARG" ;;
    h) sed -n '2,13p' "$0"; exit 0 ;;
    *) exit 1 ;;
  esac
done

[ -f "$JOBLIST" ] || {
  echo "joblist not found: $JOBLIST"
  echo "  run extract_chairs.py first"
  exit 1
}

KEYWORDS="! OPT FREQ $METHOD $SOLVENT"

# dispersion double-counting guard: exact token match, so the D4 inside
# "WB97X-D4" does not trip it
BUILTIN=$(echo "$METHOD" | grep -ciE '(WB97X-D4|WB97M-D4|WB97X-V|WB97M-V|B97M-V|B97M-D4)')
SEPARATE=$(echo "$METHOD" | awk '{for(i=1;i<=NF;i++)
  if (toupper($i)=="D4"||toupper($i)=="D3"||toupper($i)=="D3BJ"||toupper($i)=="D3ZERO")
    print "yes"}' | head -1)
if [ "$BUILTIN" -gt 0 ] && [ -n "$SEPARATE" ]; then
  echo "WARNING: the functional already includes dispersion, but the method"
  echo "         line also names a separate D3/D4 keyword, which double-counts"
  echo "         it.  Method: $METHOD"
fi

mkdir -p "$OUTDIR"
: > "$OUTDIR/joblist.txt"

made=0; missing=0
while read -r n; do
  [ -z "$n" ] && continue
  src="selected/$n.xyz"
  if [ ! -f "$src" ]; then
    echo "NO XYZ: $src"; missing=$((missing + 1)); continue
  fi
  {
    echo "$KEYWORDS"
    echo "%pal nprocs $NPROCS end"
    echo "%maxcore $MAXCORE"
    echo "* xyz $CHARGE $MULT"
    tail -n +3 "$src"
    echo "*"
  } > "$OUTDIR/${n}_${TAG}.inp"
  echo "${n}_${TAG}" >> "$OUTDIR/joblist.txt"
  made=$((made + 1))
done < "$JOBLIST"

echo "----"
echo "keywords : $KEYWORDS"
echo "charge   : $CHARGE   multiplicity: $MULT"
echo "$made inputs written to $OUTDIR/"
[ $missing -gt 0 ] && echo "$missing structure(s) had no source geometry"

# every input must carry as many atoms as its source geometry
bad=0
while read -r m; do
  n="${m%_$TAG}"
  want=$(head -1 "selected/$n.xyz" | tr -d '[:space:]')
  got=$(awk '/^\* xyz/{f=1;next} /^\*$/{f=0} f' "$OUTDIR/${m}.inp" | grep -c .)
  [ "$want" = "$got" ] || {
    echo "ATOM COUNT MISMATCH: $m ($want vs $got)"; bad=$((bad + 1))
  }
done < "$OUTDIR/joblist.txt"
[ $bad -eq 0 ] && echo "atom counts verified"

echo "slurm array: --array=1-$made"
