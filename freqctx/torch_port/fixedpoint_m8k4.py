"""Bits demandes par RZF / WMMSE (forme Gram) en virgule fixe emulee, en M8K4 sur les canaux Sionna de la v0
(eval_umi / eval_ericsson exportes par torch_port/export_v0.py, CSI PARFAIT, puissances reelles), a 20 et
30 dB : reprend torch_port/fixedpoint_classical.py SANS LE MODIFIER (evaluate, FX ; le bruit est un attribut
de module, NOISE, reecrit dynamiquement dans fixedpoint_classical et stecath, comme dense_curves_dec1).
Sert a fixer la largeur des classiques dans torch_port/v0_quant_report.py (au lieu de la reprendre du M64K4).

    CUDA_VISIBLE_DEVICES="" python -u -m torch_port.fixedpoint_m8k4 [--n 4000]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import torch_port.fixedpoint_classical as fxc
import torch_port.stecath as st

DATA = "/export/tmp/sala/freqctx/data/v0quant"
OUT = "/users/sala/Documents/test_projet/Trans/freq/Sionna/freqctx/results/phase19/fixedpoint_m8k4.json"
BITS = list(range(8, 21))
ITERS = [5, 30, 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--sets", default="umi,ericsson")
    a = ap.parse_args()
    torch.set_num_threads(8)
    rng = np.random.default_rng(0)
    out = {"meta": {"note": __doc__.split("\n")[0], "n": a.n, "bits": BITS, "iters": ITERS,
                    "critere": "plus petite largeur b (signe compris) telle que toutes les largeurs >= b restent a "
                               "0,1 bps/Hz du flottant (variante peruser de fixedpoint_classical)"}, "sets": {}}
    for name in a.sets.split(","):
        h = np.load(os.path.join(DATA, f"eval_{name}.npz"))["h"].reshape(-1, 4, 8)
        idx = rng.choice(h.shape[0], a.n, replace=False)
        H = torch.from_numpy(np.conj(h[idx])).to(torch.complex64)          # convention du labo : y = conj(H) W s
        out["sets"][name] = {}
        for snr in (20, 30):
            t0 = time.time()
            fxc.NOISE = st.NOISE = 10 ** (-snr / 10)
            with torch.no_grad():
                fl = fxc.evaluate(H, fxc.FX(None), ITERS)
                res = {b: fxc.evaluate(H, fxc.FX(b), ITERS) for b in BITS}
            mb = {}
            for meth, v in fl.items():
                if meth == "fail":
                    continue
                good = [b for b in BITS if all(res[bb].get(meth, 0) >= v - 0.1 for bb in BITS if bb >= b)]
                mb[meth] = min(good) if good else None
            out["sets"][name][f"{snr}dB"] = {"flottant": fl, "par_bits": res, "bits_min_0.1bps": mb}
            print(name, snr, "dB : flottant", {k: round(x, 3) for k, x in fl.items() if k != "fail"},
                  "| bits min", mb, f"({time.time() - t0:.0f} s)", flush=True)
            json.dump(out, open(OUT, "w"), indent=1)
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
