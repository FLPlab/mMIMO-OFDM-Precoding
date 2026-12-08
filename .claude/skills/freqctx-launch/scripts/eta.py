"""Duree restante d'un entrainement freqctx d'apres ses lignes de progression {'step': N, ..., 'time_s': T}.

    python3 eta.py <log> --total <pas totaux>

Extrapole lineairement sur les deux derniers points (le chargement des donnees avant le pas 1 n'entre pas
dans la pente). Sans ligne de progression, le dit et sort avec le code 1.
"""
import argparse
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--total", type=int, required=True)
a = ap.parse_args()

pts = []
for line in open(a.log, errors="replace"):
    s, t = re.search(r"'step':\s*(\d+)", line), re.search(r"'time_s':\s*([\d.]+)", line)
    if s and t:
        pts.append((int(s.group(1)), float(t.group(1))))
if len(pts) < 2:
    print("pas assez de lignes {'step', 'time_s'} pour estimer (%d)" % len(pts))
    sys.exit(1)
(s0, t0), (s1, t1) = pts[-2], pts[-1]
rate = (t1 - t0) / max(s1 - s0, 1)
left = max(a.total - s1, 0) * rate
fmt = lambda x: "%d h %02d min" % (x // 3600, x % 3600 // 60)
print("pas %d / %d, %.3f s/pas, ecoule %s, restant ~%s, total ~%s"
      % (s1, a.total, rate, fmt(t1), fmt(left), fmt(t1 + left)))
