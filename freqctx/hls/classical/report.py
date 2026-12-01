"""Tableau de comparaison FPGA : RZF / R-WMMSE (hls_work/classical_*) et notre precodeur replie (l2_fold8_l03_d, ...).
Lit les rapports Vitis/Vivado : cosimulation (latence, intervalle), implementation (ressources, WNS), puissance
(vectorless et, si presente, avec activite SAIF de la cosimulation).

    python -m hls.classical.report
"""
import glob
import json
import os
import re

HW = "/users/sala/Documents/test_projet/hls_work"
OUT = "/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/classical_fpga/fpga_table.json"
U280 = {"LUT": 1303680, "FF": 2607360, "DSP": 9024, "BRAM": 2016, "URAM": 960}
SC_5G = 3276 / 0.5e-3                       # 100 MHz a 30 kHz : 3 276 SC par creneau de 0,5 ms


def _num(s):
    return float(s.replace(",", ""))


def util(path):
    t = open(path).read()
    g = lambda pat: int(_num(re.search(pat, t).group(1)))
    return {"LUT": g(r"\| CLB LUTs\s+\|\s+([\d,]+)"), "FF": g(r"\| CLB Registers\s+\|\s+([\d,]+)"),
            "DSP": g(r"\| DSPs\s+\|\s+([\d,]+)"), "BRAM": float(re.search(r"\| Block RAM Tile\s+\|\s+([\d.]+)", t).group(1)),
            "URAM": g(r"\| URAM\s+\|\s+([\d,]+)")}


def timing(path):
    t = open(path).read()
    m = re.search(r"WNS\(ns\).*\n.*\n\s+(-?[\d.]+)", t)
    return float(m.group(1))


def power(path):
    t = open(path).read()
    d = float(re.search(r"\| Dynamic \(W\)\s+\|\s+([\d.]+)", t).group(1))
    s = float(re.search(r"\| Device Static \(W\)\s+\|\s+([\d.]+)", t).group(1))
    h = re.search(r"\|\s+inst\s+\|\s+([\d.]+)", t)
    m = re.search(r"Design Nets Matched\s+\|\s+(.*?)\s+\|", t)
    return {"dyn_W": d, "static_W": s, "inst_W": float(h.group(1)) if h else None, "matched": m.group(1) if m else None}


def cosim(path):
    t = open(path).read()
    m = re.search(r"Verilog\|\s*(\w+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)", t)
    if not m:
        return None
    return {"status": m.group(1), "lat_min": int(m.group(2)), "lat_max": int(m.group(4)),
            "ii_min": int(m.group(5)), "ii_avg": int(m.group(6)), "ii_max": int(m.group(7)), "total": int(m.group(8))}


def collect(var, impl="impl_34"):
    d = os.path.join(HW, var)
    r = {"var": var}
    ip = os.path.join(d, impl)
    u = glob.glob(os.path.join(ip, "*_utilization_routed.rpt"))
    u = [p for p in u if "hierarchical" not in p and "bd_0" not in p]
    if u:
        r["util"] = util(u[0])
        tp = [p for p in glob.glob(os.path.join(ip, "*_timing_routed.rpt")) if "bd_0" not in p]
        if tp:
            ck = float(impl.split("_")[1]) / 10
            r["clock_ns"] = ck
            r["wns_ns"] = timing(tp[0])
            r["fmax_MHz"] = 1000.0 / (ck - r["wns_ns"])
        pp = glob.glob(os.path.join(ip, "bd_0_wrapper_power_routed.rpt"))
        if pp:
            r["power_vectorless"] = power(pp[0])
    for cs in sorted(glob.glob(os.path.join(d, "cs*", "power_saif.rpt"))):
        r["power_saif"] = power(cs)
        r["power_saif_src"] = cs
    for c in sorted(glob.glob(os.path.join(d, "**", "*_cosim.rpt"), recursive=True)):
        cc = cosim(c)
        if cc:
            r.setdefault("cosim", {})[os.path.relpath(c, d)] = cc
    return r


if __name__ == "__main__":
    import sys
    rows = [collect(v, *rest) for v, *rest in (a.split(":") for a in (sys.argv[1:] or ["l2_fold8_l03_d"]))]
    print(json.dumps(rows, indent=1))
