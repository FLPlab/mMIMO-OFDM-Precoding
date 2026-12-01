"""Genere un projet HLS RZF / R-WMMSE (hls/classical/classical.cpp + config.h, tables.h, vectors.h, tb.cpp, Tcl).
Les sorties attendues viennent de hls/classical/intref_classical.py (bit a bit).

    python -m hls.classical.gen --algo wmmse --bits 13 --niter 5 --n 128 --out /users/sala/Documents/test_projet/hls_work/classical_w13
    cd <out> && g++ -O2 -I$VITIS_HLS/include -o tb_native tb.cpp classical.cpp && ./tb_native
"""
import argparse
import os
import shutil

import numpy as np

from hls.classical.intref_classical import K, M, TBL, IntClassical, inputs

HERE = os.path.dirname(os.path.abspath(__file__))
PART = "xcu280-fsvh2892-2L-e"


def arr(name, a, ctype):
    a = np.asarray(a)
    dims = "".join(f"[{d}]" for d in a.shape)
    body = ",".join(str(int(v)) for v in a.reshape(-1))
    return f"static const {ctype} {name}{dims} = {{{body}}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["rzf", "wmmse"], required=True)
    ap.add_argument("--bits", type=int, default=13)
    ap.add_argument("--niter", type=int, default=5, help="iterations WMMSE du banc de test (entree a l'execution)")
    ap.add_argument("--n", type=int, default=128, help="sous-porteuses de test (multiple de 64)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--aii", type=int, default=2, help="cycles par antenne (G et W)")
    ap.add_argument("--eii", type=int, default=None, help="II du moteur (defaut : 4 WMMSE, 16 RZF)")
    ap.add_argument("--pii", type=int, default=16)
    ap.add_argument("--clock", type=float, default=4.0)
    ap.add_argument("--mullat", type=int, default=3, help="latence des multiplieurs DSP (config_op ; 0 = choix Vitis)")
    ap.add_argument("--emul", type=int, default=None, help="multiplieurs du moteur (ALLOCATION ; defaut ~ 900 / EII)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from torch_port.stecath import draw, pool
    wm = a.algo == "wmmse"
    niter = a.niter if wm else 0
    eii = a.eii or (4 if wm else 16)
    ic = IntClassical(a.bits)
    fx = ic.fx
    H = draw(pool(), a.n, seed=a.seed)
    mr, mi, ex, n0m, n0e = inputs(H)
    wr, wi = ic.forward(mr, mi, ex, n0m, n0e, iters=niter)
    gsh = 10                                       # G'_kk dans [1/4, 128] : decalage d'alignement <= 9 (borne exacte)
    assert fx.peak["g_shift"] <= gsh - 1
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(HERE, "classical.cpp"), a.out)
    cfg = f"""// Genere par hls/classical/gen.py
#pragma once
#include <ap_int.h>
#define K_USERS {K}
#define M_ANT {M}
#define N_SC 64
#define BITS {a.bits}
#define GUARD {fx.GB}
#define TBL {TBL}
#define FO {fx.FO}
#define WO {fx.WO}
#define GSH {gsh}
#define WMMSE {int(wm)}
#define AII {a.aii}
#define PII {a.pii}
#define EII {eii}
#define EMUL {a.emul or -(-960 // eii)}
#define GMUL {-(-36 // a.aii)}
#define WMUL {-(-64 // a.aii)}
#define HW_DEPTH {2 * 64 * M if wm else 64 * M}
#define CS_DEPTH {64 if wm else 2}
typedef ap_int<16> mant_t;
typedef ap_int<8> ex_t;
typedef ap_int<WO> wout_t;
void classical(const mant_t mr[N_SC][K_USERS][M_ANT], const mant_t mi[N_SC][K_USERS][M_ANT], const ex_t ex[N_SC][K_USERS],
               const mant_t n0m[N_SC], const ex_t n0e[N_SC], const ap_uint<10> niter,
               wout_t w_re[N_SC][M_ANT][K_USERS], wout_t w_im[N_SC][M_ANT][K_USERS]);
"""
    open(os.path.join(a.out, "config.h"), "w").write(cfg)
    tb = "// Genere par hls/classical/gen.py\n#pragma once\n#include \"config.h\"\n"
    tb += arr("RCP", fx.RCP, "ap_int<BITS + 1>") + arr("RSE", fx.RSE, "ap_int<BITS + 1>") + arr("RSO", fx.RSO, "ap_int<BITS + 1>")
    open(os.path.join(a.out, "tables.h"), "w").write(tb)
    v = f"// Genere par hls/classical/gen.py : entrees et sorties attendues (intref_classical.py)\n#pragma once\n"
    v += f"#define N_VEC {a.n}\n#define NITER {niter}\n"
    v += arr("MR", mr, "short") + arr("MI", mi, "short") + arr("EX", ex, "signed char")
    v += arr("N0M", n0m, "short") + arr("N0E", n0e, "signed char")
    v += arr("W_RE", wr, "int") + arr("W_IM", wi, "int")
    open(os.path.join(a.out, "vectors.h"), "w").write(v)
    open(os.path.join(a.out, "tb.cpp"), "w").write(r"""// Genere par hls/classical/gen.py : compare la sortie C++ a la reference entiere, bit a bit.
#include "config.h"
#include "vectors.h"
#include <cstdio>
#include <cstdlib>

static mant_t mr[N_SC][K_USERS][M_ANT], mi[N_SC][K_USERS][M_ANT], n0m[N_SC];
static ex_t ex[N_SC][K_USERS], n0e[N_SC];
static wout_t wr[N_SC][M_ANT][K_USERS], wi[N_SC][M_ANT][K_USERS];

int main() {
    long nerr = 0, maxd = 0;
    for (int b = 0; b < N_VEC / N_SC; b++) {
        for (int s = 0; s < N_SC; s++) {
            const int n = b * N_SC + s;
            n0m[s] = N0M[n]; n0e[s] = N0E[n];
            for (int k = 0; k < K_USERS; k++) {
                ex[s][k] = EX[n][k];
                for (int m = 0; m < M_ANT; m++) { mr[s][k][m] = MR[n][k][m]; mi[s][k][m] = MI[n][k][m]; }
            }
        }
        classical(mr, mi, ex, n0m, n0e, NITER, wr, wi);
        for (int s = 0; s < N_SC; s++)
            for (int m = 0; m < M_ANT; m++)
                for (int k = 0; k < K_USERS; k++) {
                    const int n = b * N_SC + s;
                    long dr = labs((long)wr[s][m][k].to_int() - W_RE[n][m][k]), di = labs((long)wi[s][m][k].to_int() - W_IM[n][m][k]);
                    if (dr || di) nerr++;
                    if (dr > maxd) maxd = dr;
                    if (di > maxd) maxd = di;
                }
    }
    printf("ecart max = %ld, elements differents = %ld sur %d (%d sous-porteuses, %d iterations)\n", maxd, nerr,
           N_VEC * M_ANT * K_USERS, N_VEC, NITER);
    printf("%s\n", nerr == 0 ? "PASS (identique a la reference entiere)" : "FAIL");
    return nerr == 0 ? 0 : 1;
}
""")
    for name, steps in (("run_csim.tcl", "csim_design -O\n"), ("run_synth.tcl", "csim_design -O\ncsynth_design\n")):
        open(os.path.join(a.out, name), "w").write(
            f"open_project -reset classical_prj\nset_top classical\nadd_files classical.cpp\n"
            f"add_files -tb tb.cpp\nopen_solution -reset solution1\nset_part {PART}\n"
            f"create_clock -period {a.clock} -name default\n"
            + (f"config_op mul -impl dsp -latency {a.mullat}\n" if a.mullat else "") + f"{steps}exit\n")
    print(f"{a.out} : {a.algo} b={a.bits} niter={niter} eii={eii} aii={a.aii} gsh={gsh} FO={fx.FO} WO={fx.WO}")
    print("max |x| :", {k: int(v).bit_length() + 1 for k, v in fx.peak.items()})


if __name__ == "__main__":
    main()
