// RZF / R-WMMSE (forme Gram) en virgule flottante par bloc, mantisses BITS bits : memes calculs, dans le meme ordre,
// que hls/classical/intref_classical.py (reference entiere, bit a bit). config.h et tables.h : hls/classical/gen.py.
// Architecture : DATAFLOW de 4 processus, 64 sous-porteuses par appel.
//   load_gram : 1 antenne / AII cycles, h' quantifie -> FIFO h_w (pour W) ; G' accumule (10 entrees) par SC.
//   prep_sc   : par SC, normalisation de G' par colonne, alignement, bruit par utilisateur.
//   engine    : (WMMSE) boucle aplatie (iteration, SC), etat C, T par SC en memoire, recurrence de distance NSC ;
//               (RZF) une passe par SC.
//   wstage    : W = h'^H C, 1 antenne / AII cycles, sortie en virgule fixe.
#include "config.h"
#include "tables.h"
#include <hls_stream.h>

static const int K = K_USERS, M = M_ANT, NSC = N_SC;
static const int B = BITS - 1, FN = BITS - 2, FB = BITS - 2, GB = GUARD;
static const int LIM = (1 << B) - 1;
static const int WLIM = (1 << (WO - 1)) - 1;
static const int EMIN = -4096;

typedef ap_int<BITS> mt;                 // mantisse
typedef ap_int<16> et;                   // exposant
typedef ap_int<16> ei;                   // arithmetique d'exposants et de decalages (|.| < 2^15)
typedef ap_int<2 * BITS + 8> gacc_t;     // accumulateur de G'
typedef ap_int<BITS + GSH> ga_t;         // G' aligne (decalage <= GSH - 1)

struct hgrp_t { mt r[K], i[K]; };
struct gsc_t { gacc_t r[K][K], i[K][K]; ex_t ex[K]; mant_t n0m; ex_t n0e; };
struct cst_t { mt gr[K][K], gi[K][K]; et ge[K]; ga_t ar[K][K], ai[K][K]; et gmin; mt num; et nue[K]; et ex[K]; };
struct cmat { mt r[K][K], i[K][K]; et e[K]; };   // matrice a exposant par colonne

// ---------------------------------------------------------------------------------------------------------------
template<int W> static inline ei blen(ap_uint<W> a) {
#pragma HLS INLINE
    ei n = 0;
    for (int i = 0; i < W; i++) {
#pragma HLS UNROLL
        if (a[i]) n = i + 1;
    }
    return n;
}
template<int W> static inline ap_uint<W> uabs(ap_int<W> x) {
#pragma HLS INLINE
    ap_int<W + 1> t = x;
    return (ap_uint<W>)(t < 0 ? (ap_int<W + 1>)(-t) : t);
}
static inline mt satm(ap_int<64> t) {
#pragma HLS INLINE
    return t > LIM ? mt(LIM) : (t < -LIM ? mt(-LIM) : mt(t)); }
// round(x / 2^s) (au plus proche, vers le haut) pour s > 0 ; x 2^-s pour s <= 0 (|s| borne par l'appelant)
template<int W> static inline ap_int<W + BITS + 8> rshift(ap_int<W> x, ei s) {
    ap_int<W + BITS + 8> t = x;
    if (s > W + 1) return 0;
    if (s > 0) { t += ((ap_int<W + BITS + 8>)1) << (s - 1); return t >> s; }
    return t << (-s);
}
template<int W> static inline mt rsat(ap_int<W> x, ei s) {
    return satm((ap_int<64>)rshift<W>(x, s)); }
// floor((x << GB) / 2^s), s >= 0
template<int W> static inline ap_int<W + GB> algn(ap_int<W> x, ei s) {
    ap_int<W + GB> y = ((ap_int<W + GB>)x) << GB;
    if (s >= W + GB) return y < 0 ? (ap_int<W + GB>)(-1) : (ap_int<W + GB>)0;
    return y >> s;
}
static inline ei imax(ei a, ei b) {
#pragma HLS INLINE
    return a > b ? a : b;
}

// normalisation d'un element (reel / complexe) et d'un bloc complexe de N elements
template<int W> static inline void normr(ei e, ap_int<W> x, et& eo, mt& m) {
    ap_uint<W> a = uabs<W>(x);
    ei sh = blen<W>(a) - B;
    m = rsat<W>(x, sh);
    eo = a == 0 ? (et)EMIN : (et)(e + sh);
}
template<int W> static inline void normc1(ei e, ap_int<W> xr, ap_int<W> xi, et& eo, mt& mr, mt& mi) {
    ap_uint<W> a = uabs<W>(xr), b = uabs<W>(xi);
    if (b > a) a = b;
    ei sh = blen<W>(a) - B;
    mr = rsat<W>(xr, sh); mi = rsat<W>(xi, sh);
    eo = a == 0 ? (et)EMIN : (et)(e + sh);
}
template<int W, int N> static inline void normc(ei e, const ap_int<W> xr[N], const ap_int<W> xi[N], et& eo, mt mr[N], mt mi[N]) {
    ap_uint<W> a = 0;
    for (int n = 0; n < N; n++) {
        ap_uint<W> u = uabs<W>(xr[n]), v = uabs<W>(xi[n]);
        if (u > a) a = u;
        if (v > a) a = v;
    }
    ei sh = blen<W>(a) - B;
    for (int n = 0; n < N; n++) { mr[n] = rsat<W>(xr[n], sh); mi[n] = rsat<W>(xi[n], sh); }
    eo = a == 0 ? (et)EMIN : (et)(e + sh);
}
// m 2^e -> entier en unites 2^-F, sature sur BITS bits
template<int W> static inline mt to_fix(ei e, ap_int<W> m, ei F) {
    ei s = -(e + F);
    if (s < -(B + 1)) s = -(B + 1);
    return rsat<W>(m, s);
}

// reciproque et inverse de racine : table de 256 valeurs + un tour de Newton
static void recip(ei e, mt m, et& eo, mt& mo) {
#pragma HLS INLINE
    mt mm = m <= 0 ? mt(1 << (B - 1)) : m;
    ap_uint<TBL> idx = (ap_uint<TBL>)(mm >> (FN - TBL));
    ap_int<BITS + 1> y = RCP[idx];
    ap_int<2 * BITS + 2> p0 = mm * y;
    ap_int<BITS + 3> p = (ap_int<BITS + 3>)rshift<2 * BITS + 2>(p0, FN);
    ap_int<BITS + 3> t = (ap_int<BITS + 3>)(2 << FN) - p;
    ap_int<2 * BITS + 4> y1 = y * t;
    ap_int<BITS + 4> y2 = (ap_int<BITS + 4>)rshift<2 * BITS + 4>(y1, FN);
    normr<BITS + 4>(-2 * FN - e, y2, eo, mo);
}
static void rsqrt(ei e, mt m, et& eo, mt& mo) {
#pragma HLS INLINE
    mt mm = m <= 0 ? mt(1 << (B - 1)) : m;
    ei e1 = e + FN;
    bool odd = e1 & 1;
    ap_uint<TBL> idx = (ap_uint<TBL>)(mm >> (FN - TBL));
    ap_int<BITS + 1> y = odd ? RSO[idx] : RSE[idx];
    ap_int<BITS + 2> mq = odd ? (ap_int<BITS + 2>)(((ap_int<BITS + 2>)mm) << 1) : (ap_int<BITS + 2>)mm;
    ap_int<2 * BITS + 2> yy0 = y * y;
    ap_int<BITS + 3> yy = (ap_int<BITS + 3>)rshift<2 * BITS + 2>(yy0, FN);
    ap_int<2 * BITS + 5> p0 = mq * yy;
    ap_int<BITS + 4> p = (ap_int<BITS + 4>)rshift<2 * BITS + 5>(p0, FN + 1);
    ap_int<BITS + 4> t = (ap_int<BITS + 4>)(3 << (FN - 1)) - p;
    ap_int<2 * BITS + 5> y1 = y * t;
    ap_int<BITS + 5> y2 = (ap_int<BITS + 5>)rshift<2 * BITS + 5>(y1, FN);
    normr<BITS + 5>(-FN - ((e1 - (odd ? 1 : 0)) >> 1), y2, eo, mo);
}

// ---------------------------------------------------------------------------------------------------------------
// preparation par SC : G' par colonne et aligne, bruit par utilisateur
static void prep_one(const gsc_t& g, cst_t& c) {
#pragma HLS INLINE
    for (int j = 0; j < K; j++) {
        gacc_t xr[K], xi[K];
        for (int i = 0; i < K; i++) { xr[i] = g.r[i][j]; xi[i] = g.i[i][j]; }
        mt mr[K], mi[K];
        normc<2 * BITS + 8, K>(-2 * B, xr, xi, c.ge[j], mr, mi);
        for (int i = 0; i < K; i++) { c.gr[i][j] = mr[i]; c.gi[i][j] = mi[i]; }
    }
    ei gmin = c.ge[0];
    for (int j = 1; j < K; j++) if (c.ge[j] < gmin) gmin = c.ge[j];
    c.gmin = gmin;
    for (int j = 0; j < K; j++) {
        ei sh = c.ge[j] - gmin;
        for (int i = 0; i < K; i++) {
            c.ar[i][j] = ((ga_t)c.gr[i][j]) << sh;
            c.ai[i][j] = ((ga_t)c.gi[i][j]) << sh;
        }
    }
    et en0;
    normr<16>(g.n0e, (ap_int<16>)g.n0m, en0, c.num);
    for (int k = 0; k < K; k++) { c.nue[k] = en0 - 2 * (g.ex[k] + 15); c.ex[k] = g.ex[k]; }
}

// scalaires RZF : rho = rsqrt(G'_kk + K nu_k), u = rho, beta = s, v = rho / d
static void rzf_scalars(const cst_t& c, mt ur[K], mt ui[K], et eu[K], mt rm[K], et er[K], mt bm[K], et be[K],
                        mt vm[K], et ev[K]) {
#pragma HLS INLINE
    for (int k = 0; k < K; k++) {
        ei e1 = c.ge[k], e2 = c.nue[k] + 2;
        ei em = imax(e1, e2);
        ap_int<BITS + GB + 1> s = (ap_int<BITS + GB + 1>)algn<BITS>(c.gr[k][k], em - e1) + algn<BITS>(c.num, em - e2);
        normr<BITS + GB + 1>(em - GB, s, be[k], bm[k]);
        rsqrt(be[k], bm[k], er[k], rm[k]);
        ur[k] = rm[k]; ui[k] = 0; eu[k] = er[k];
        vm[k] = rm[k]; ev[k] = er[k] - (c.ex[k] + 15);
    }
}

// scalaires WMMSE a partir de T = G' C
static void wmmse_scalars(const cst_t& c, const cmat& T, mt ur[K], mt ui[K], et eu[K], mt rm[K], et er[K], mt bm[K],
                          et be[K], mt vm[K], et ev[K]) {
#pragma HLS INLINE
    typedef ap_int<2 * BITS + 1> p2_t;
    p2_t P2[K][K];
    for (int k = 0; k < K; k++)
        for (int j = 0; j < K; j++) P2[k][j] = T.r[k][j] * T.r[k][j] + T.i[k][j] * T.i[k][j];
    et eipn[K], etot[K], ert[K], eri[K], eg[K], ewi[K], eom[K], eg2[K], ea[K], es2[K];
    mt ipn[K], tot[K], rt[K], ri[K], gr[K], gi[K], winv[K], om[K], g2[K], a[K], s2[K];
    for (int k = 0; k < K; k++) {
        normr<2 * BITS + 1>(2 * T.e[k], P2[k][k], es2[k], s2[k]);
        ei em = c.nue[k];
        for (int d = 1; d < K; d++) em = imax(em, 2 * T.e[(k + d) % K]);
        ap_int<2 * BITS + GB + 3> s = algn<BITS>(c.num, em - c.nue[k]);
        for (int d = 1; d < K; d++) {
            const int j = (k + d) % K;
            s += algn<2 * BITS + 1>(P2[k][j], em - 2 * T.e[j]);
        }
        normr<2 * BITS + GB + 3>(em - GB, s, eipn[k], ipn[k]);
        ei em2 = imax(eipn[k], es2[k]);
        ap_int<BITS + GB + 1> s3 = (ap_int<BITS + GB + 1>)algn<BITS>(ipn[k], em2 - eipn[k]) + algn<BITS>(s2[k], em2 - es2[k]);
        normr<BITS + GB + 1>(em2 - GB, s3, etot[k], tot[k]);
        recip(etot[k], tot[k], ert[k], rt[k]);
        recip(eipn[k], ipn[k], eri[k], ri[k]);
        ap_int<2 * BITS> xr = T.r[k][k] * rt[k], xi = -(T.i[k][k] * rt[k]);
        normc1<2 * BITS>(T.e[k] + ert[k], xr, xi, eg[k], gr[k], gi[k]);
        normr<2 * BITS>(eipn[k] + ert[k], (ap_int<2 * BITS>)(ipn[k] * rt[k]), ewi[k], winv[k]);
        normr<2 * BITS>(etot[k] + eri[k], (ap_int<2 * BITS>)(tot[k] * ri[k]), eom[k], om[k]);
        normr<2 * BITS + 1>(2 * eg[k], (ap_int<2 * BITS + 1>)(gr[k] * gr[k] + gi[k] * gi[k]), eg2[k], g2[k]);
        normr<2 * BITS>(eom[k] + eg2[k], (ap_int<2 * BITS>)(om[k] * g2[k]), ea[k], a[k]);
    }
    ei emu = ea[0] + c.nue[0];
    for (int k = 1; k < K; k++) emu = imax(emu, ea[k] + c.nue[k]);
    ap_int<2 * BITS + GB + 2> smu = 0;
    for (int k = 0; k < K; k++) smu += algn<2 * BITS>((ap_int<2 * BITS>)(a[k] * c.num), emu - (ea[k] + c.nue[k]));
    et emu2; mt mu;
    normr<2 * BITS + GB + 2>(emu - GB, smu, emu2, mu);
    for (int k = 0; k < K; k++) {
        et emw; mt mw;
        normr<2 * BITS>(emu2 + ewi[k], (ap_int<2 * BITS>)(mu * winv[k]), emw, mw);
        ei e1 = eg2[k] + c.ge[k];
        ei em = imax(e1, emw);
        ap_int<2 * BITS + GB + 1> s = (ap_int<2 * BITS + GB + 1>)algn<2 * BITS>((ap_int<2 * BITS>)(g2[k] * c.gr[k][k]), em - e1)
                                      + algn<BITS>(mw, em - emw);
        normr<2 * BITS + GB + 1>(em - GB, s, be[k], bm[k]);
        rsqrt(be[k], bm[k], er[k], rm[k]);
        ap_int<2 * BITS> xr = gr[k] * rm[k], xi = -(gi[k] * rm[k]);
        normc1<2 * BITS>(eg[k] + er[k], xr, xi, eu[k], ur[k], ui[k]);
        vm[k] = rm[k]; ev[k] = er[k];
    }
}

// B'' en Q1.(BITS-2) : triangle inferieur conj(u_i) G'_ij u_j, diagonale rho_k^2 beta_k
static void build_B(const cst_t& c, const mt ur[K], const mt ui[K], const et eu[K], const mt rm[K], const et er[K],
                    const mt bm[K], const et be[K], mt Bd[K], mt Br[K][K], mt Bi[K][K]) {
#pragma HLS INLINE
    for (int i = 0; i < K; i++)
        for (int j = 0; j < i; j++) {
            ap_int<2 * BITS + 1> xr = ur[i] * ur[j] + ui[i] * ui[j];
            ap_int<2 * BITS + 1> xi = ur[i] * ui[j] - ui[i] * ur[j];
            et e; mt uur, uui;
            normc1<2 * BITS + 1>(eu[i] + eu[j], xr, xi, e, uur, uui);
            ap_int<2 * BITS + 1> pr = uur * c.gr[i][j] - uui * c.gi[i][j];
            ap_int<2 * BITS + 1> pi = uur * c.gi[i][j] + uui * c.gr[i][j];
            Br[i][j] = to_fix<2 * BITS + 1>(e + c.ge[j], pr, FB);
            Bi[i][j] = to_fix<2 * BITS + 1>(e + c.ge[j], pi, FB);
        }
    for (int k = 0; k < K; k++) {
        et e2; mt r2;
        normr<2 * BITS>(2 * er[k], (ap_int<2 * BITS>)(rm[k] * rm[k]), e2, r2);
        Bd[k] = to_fix<2 * BITS>(e2 + be[k], (ap_int<2 * BITS>)(r2 * bm[k]), FB);
    }
}

// X = B''^-1 par LDL^H (V = L D), L^-1 par lignes, X = L^-H D^-1 L^-1 (exposant par colonne)
static void ldl_inv(const mt Bd[K], const mt Br[K][K], const mt Bi[K][K], cmat& X) {
#pragma HLS INLINE
    typedef ap_int<2 * BITS + 1> pr_t;
    typedef ap_int<2 * BITS + GB + 4> sacc_t;
    mt Lr[K][K], Li[K][K], Vr[K][K], Vi[K][K];
    et eL[K], eV[K], de[K], ie[K];
    mt dm[K], im[K];
    for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) { Lr[i][j] = 0; Li[i][j] = 0; Vr[i][j] = 0; Vi[i][j] = 0; }
    for (int j = 0; j < K; j++) {
        ei em = -FB;
        for (int l = 0; l < j; l++) em = imax(em, eV[l] + eL[l]);
        sacc_t sr[K], si[K];
        for (int i = j; i < K; i++) {
            mt b_r = i == j ? Bd[j] : Br[i][j];
            mt b_i = i == j ? mt(0) : Bi[i][j];
            sr[i] = algn<BITS>(b_r, em + FB);
            si[i] = algn<BITS>(b_i, em + FB);
            for (int l = 0; l < j; l++) {
                pr_t pr = Vr[i][l] * Lr[j][l] + Vi[i][l] * Li[j][l];
                pr_t pi = Vi[i][l] * Lr[j][l] - Vr[i][l] * Li[j][l];
                ei s = em - (eV[l] + eL[l]);
                sr[i] += algn<2 * BITS + 1>((pr_t)(-pr), s);
                si[i] += algn<2 * BITS + 1>((pr_t)(-pi), s);
            }
        }
        ei es = em - GB;
        et e_d; mt m_d;
        normr<2 * BITS + GB + 4>(es, sr[j], e_d, m_d);
        bool low = (m_d <= 0) || (e_d + B <= -BITS);
        if (low) { m_d = mt(1 << (B - 1)); e_d = -BITS - (B - 1); }
        dm[j] = m_d; de[j] = e_d;
        recip(e_d, m_d, ie[j], im[j]);
        if (j < K - 1) {
            sacc_t nr[K], ni[K];
            for (int i = 0; i < K; i++) { nr[i] = i > j ? sr[i] : (sacc_t)0; ni[i] = i > j ? si[i] : (sacc_t)0; }
            et en; mt qr[K], qi[K];
            normc<2 * BITS + GB + 4, K>(es, nr, ni, en, qr, qi);
            ap_int<2 * BITS> xr[K], xi[K];
            for (int i = 0; i < K; i++) { xr[i] = i > j ? (ap_int<2 * BITS>)(qr[i] * im[j]) : (ap_int<2 * BITS>)0; xi[i] = i > j ? (ap_int<2 * BITS>)(qi[i] * im[j]) : (ap_int<2 * BITS>)0; }
            mt lr[K], li[K];
            normc<2 * BITS, K>(en + ie[j], xr, xi, eL[j], lr, li);
            for (int i = 0; i < K; i++) { xr[i] = i > j ? (ap_int<2 * BITS>)(lr[i] * dm[j]) : (ap_int<2 * BITS>)0; xi[i] = i > j ? (ap_int<2 * BITS>)(li[i] * dm[j]) : (ap_int<2 * BITS>)0; }
            mt vr[K], vi[K];
            normc<2 * BITS, K>(eL[j] + de[j], xr, xi, eV[j], vr, vi);
            for (int i = j + 1; i < K; i++) { Lr[i][j] = lr[i]; Li[i][j] = li[i]; Vr[i][j] = vr[i]; Vi[i][j] = vi[i]; }
        }
    }
    // lignes de L^-1
    mt Ur[K][K], Ui[K][K];
    et eU[K];
    for (int j = 0; j < K; j++) { Ur[0][j] = j == 0 ? mt(1 << (B - 1)) : mt(0); Ui[0][j] = 0; }
    eU[0] = -(B - 1);
    for (int i = 1; i < K; i++) {
        ei em = -(B - 1);
        for (int l = 0; l < i; l++) em = imax(em, eL[l] + eU[l]);
        sacc_t sr[K], si[K];
        for (int j = 0; j < K; j++) {
            sr[j] = algn<BITS>(j == i ? mt(1 << (B - 1)) : mt(0), em + (B - 1));
            si[j] = algn<BITS>(mt(0), em + (B - 1));
            for (int l = 0; l < i; l++) {
                pr_t pr = 0, pi = 0;                              // U_lj = 0 pour j > l
                if (j <= l) {
                    pr = Lr[i][l] * Ur[l][j] - Li[i][l] * Ui[l][j];
                    pi = Lr[i][l] * Ui[l][j] + Li[i][l] * Ur[l][j];
                }
                ei s = em - (eL[l] + eU[l]);
                sr[j] += algn<2 * BITS + 1>((pr_t)(-pr), s);
                si[j] += algn<2 * BITS + 1>((pr_t)(-pi), s);
            }
        }
        mt qr[K], qi[K];
        normc<2 * BITS + GB + 4, K>(em - GB, sr, si, eU[i], qr, qi);
        for (int j = 0; j < K; j++) { Ur[i][j] = qr[j]; Ui[i][j] = qi[j]; }
    }
    // Y = D^-1 L^-1
    mt Yr[K][K], Yi[K][K];
    et eY[K];
    for (int l = 0; l < K; l++) {
        ap_int<2 * BITS> xr[K], xi[K];
        for (int j = 0; j < K; j++) {
            xr[j] = j <= l ? (ap_int<2 * BITS>)(Ur[l][j] * im[l]) : (ap_int<2 * BITS>)0;
            xi[j] = j <= l ? (ap_int<2 * BITS>)(Ui[l][j] * im[l]) : (ap_int<2 * BITS>)0;
        }
        mt qr[K], qi[K];
        normc<2 * BITS, K>(eU[l] + ie[l], xr, xi, eY[l], qr, qi);
        for (int j = 0; j < K; j++) { Yr[l][j] = qr[j]; Yi[l][j] = qi[j]; }
    }
    // X_ij = sum_{l >= max(i,j)} conj(U_li) Y_lj
    for (int j = 0; j < K; j++) {
        ei em = eU[j] + eY[j];
        for (int l = j + 1; l < K; l++) em = imax(em, eU[l] + eY[l]);
        sacc_t sr[K], si[K];
        for (int i = 0; i < K; i++) {
            sr[i] = 0; si[i] = 0;
            for (int l = j; l < K; l++) {
                pr_t pr = 0, pi = 0;
                if (i <= l) {
                    pr = Ur[l][i] * Yr[l][j] + Ui[l][i] * Yi[l][j];
                    pi = Ur[l][i] * Yi[l][j] - Ui[l][i] * Yr[l][j];
                }
                ei s = em - (eU[l] + eY[l]);
                sr[i] += algn<2 * BITS + 1>(pr, s);
                si[i] += algn<2 * BITS + 1>(pi, s);
            }
        }
        mt qr[K], qi[K];
        normc<2 * BITS + GB + 4, K>(em - GB, sr, si, X.e[j], qr, qi);
        for (int i = 0; i < K; i++) { X.r[i][j] = qr[i]; X.i[i][j] = qi[i]; }
    }
}

// C_ij = u_i X_ij v_j
static void new_C(const cmat& X, const mt ur[K], const mt ui[K], const et eu[K], const mt vm[K], const et ev[K], cmat& C) {
#pragma HLS INLINE
    for (int j = 0; j < K; j++) {
        ei em = eu[0] + X.e[j];
        for (int i = 1; i < K; i++) em = imax(em, eu[i] + X.e[j]);
        ap_int<2 * BITS + 1 + GB> sr[K], si[K];
        for (int i = 0; i < K; i++) {
            ap_int<2 * BITS + 1> pr = ur[i] * X.r[i][j] - ui[i] * X.i[i][j];
            ap_int<2 * BITS + 1> pi = ur[i] * X.i[i][j] + ui[i] * X.r[i][j];
            ei s = em - (eu[i] + X.e[j]);
            sr[i] = algn<2 * BITS + 1>(pr, s);
            si[i] = algn<2 * BITS + 1>(pi, s);
        }
        et e1; mt yr[K], yi[K];
        normc<2 * BITS + 1 + GB, K>(em - GB, sr, si, e1, yr, yi);
        ap_int<2 * BITS> xr[K], xi[K];
        for (int i = 0; i < K; i++) { xr[i] = yr[i] * vm[j]; xi[i] = yi[i] * vm[j]; }
        mt cr[K], ci[K];
        normc<2 * BITS, K>(e1 + ev[j], xr, xi, C.e[j], cr, ci);
        for (int i = 0; i < K; i++) { C.r[i][j] = cr[i]; C.i[i][j] = ci[i]; }
    }
}

// normalisation de puissance en forme Gram : GC = G' C, p = tr(C^H G' C), s = rsqrt(p)
static void normalize(const cst_t& c, const cmat& C, cmat& Cn, cmat& Tn, bool& bad) {
#pragma HLS INLINE
    typedef ap_int<2 * BITS + GSH + 3> gc_t;
    cmat T;
    for (int j = 0; j < K; j++) {
        gc_t xr[K], xi[K];
        for (int i = 0; i < K; i++) {
            gc_t ar = 0, ai = 0;
            for (int l = 0; l < K; l++) {
                ar += c.ar[i][l] * C.r[l][j] - c.ai[i][l] * C.i[l][j];
                ai += c.ar[i][l] * C.i[l][j] + c.ai[i][l] * C.r[l][j];
            }
            xr[i] = ar; xi[i] = ai;
        }
        mt qr[K], qi[K];
        normc<2 * BITS + GSH + 3, K>(c.gmin + C.e[j], xr, xi, T.e[j], qr, qi);
        for (int i = 0; i < K; i++) { T.r[i][j] = qr[i]; T.i[i][j] = qi[i]; }
    }
    typedef ap_int<2 * BITS + 3> q_t;
    q_t q[K];
    ei em = C.e[0] + T.e[0];
    for (int j = 0; j < K; j++) {
        q_t s = 0;
        for (int i = 0; i < K; i++) s += C.r[i][j] * T.r[i][j] + C.i[i][j] * T.i[i][j];
        q[j] = s;
        if (j > 0) em = imax(em, C.e[j] + T.e[j]);
    }
    ap_int<2 * BITS + 3 + GB + 2> sp = 0;
    for (int j = 0; j < K; j++) sp += algn<2 * BITS + 3>(q[j], em - (C.e[j] + T.e[j]));
    et ep; mt pm;
    normr<2 * BITS + 3 + GB + 2>(em - GB, sp, ep, pm);
    bad = pm <= 0;
    et es; mt sm;
    rsqrt(ep, pm < 0 ? mt(-pm) : pm, es, sm);
    for (int j = 0; j < K; j++) {
        ap_int<2 * BITS> xr[K], xi[K];
        mt qr[K], qi[K];
        for (int i = 0; i < K; i++) { xr[i] = C.r[i][j] * sm; xi[i] = C.i[i][j] * sm; }
        normc<2 * BITS, K>(C.e[j] + es, xr, xi, Cn.e[j], qr, qi);
        for (int i = 0; i < K; i++) { Cn.r[i][j] = qr[i]; Cn.i[i][j] = qi[i]; }
        for (int i = 0; i < K; i++) { xr[i] = T.r[i][j] * sm; xi[i] = T.i[i][j] * sm; }
        normc<2 * BITS, K>(T.e[j] + es, xr, xi, Tn.e[j], qr, qi);
        for (int i = 0; i < K; i++) { Tn.r[i][j] = qr[i]; Tn.i[i][j] = qi[i]; }
    }
}

// une passe du moteur : mode 0 = RZF, mode 1 = iteration WMMSE (garde : puissance <= 0 -> iteree precedente)
static void pass(const cst_t& c, const cmat& Cin, const cmat& Tin, bool mode, cmat& Cout, cmat& Tout) {
#pragma HLS INLINE
    mt ur[K], ui[K], rm[K], bm[K], vm[K];
    et eu[K], er[K], be[K], ev[K];
#if WMMSE
    if (mode) wmmse_scalars(c, Tin, ur, ui, eu, rm, er, bm, be, vm, ev);
    else
#endif
        rzf_scalars(c, ur, ui, eu, rm, er, bm, be, vm, ev);
    mt Bd[K], Br[K][K], Bi[K][K];
    build_B(c, ur, ui, eu, rm, er, bm, be, Bd, Br, Bi);
    cmat X, C, Cn, Tn;
    ldl_inv(Bd, Br, Bi, X);
    new_C(X, ur, ui, eu, vm, ev, C);
    bool bad;
    normalize(c, C, Cn, Tn, bad);
    bool keep = mode && bad;
    Cout = keep ? Cin : Cn;
    Tout = keep ? Tin : Tn;
}

// ---------------------------------------------------------------------------------------------------------------
static void load_gram(const mant_t mr[NSC][K][M], const mant_t mi[NSC][K][M], const ex_t ex[NSC][K],
                      const mant_t n0m[NSC], const ex_t n0e[NSC], hls::stream<hgrp_t>& h_w, hls::stream<gsc_t>& g_out) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION operation instances=mul limit=GMUL
    gacc_t ar[K][K], ai[K][K];
#pragma HLS ARRAY_PARTITION variable=ar complete dim=0
#pragma HLS ARRAY_PARTITION variable=ai complete dim=0
    for (int it = 0; it < NSC * M; it++) {
#pragma HLS PIPELINE II=AII
        const int sc = it / M, m = it % M;
        hgrp_t h;
        for (int k = 0; k < K; k++) {
#if BITS < 16
            h.r[k] = rsat<16>((ap_int<16>)mr[sc][k][m], 16 - BITS);
            h.i[k] = rsat<16>((ap_int<16>)mi[sc][k][m], 16 - BITS);
#else
            h.r[k] = satm(((ap_int<64>)mr[sc][k][m]) << (BITS - 16));
            h.i[k] = satm(((ap_int<64>)mi[sc][k][m]) << (BITS - 16));
#endif
        }
        h_w.write(h);
        for (int i = 0; i < K; i++)
            for (int j = i; j < K; j++) {
                gacc_t pr = h.r[i] * h.r[j] + h.i[i] * h.i[j];
                gacc_t pi = h.i[i] * h.r[j] - h.r[i] * h.i[j];
                ar[i][j] = (m == 0 ? (gacc_t)0 : ar[i][j]) + pr;
                ai[i][j] = (m == 0 ? (gacc_t)0 : ai[i][j]) + (i == j ? (gacc_t)0 : pi);
            }
        if (m == M - 1) {
            gsc_t g;
            for (int i = 0; i < K; i++)
                for (int j = 0; j < K; j++) {
                    g.r[i][j] = i <= j ? ar[i][j] : ar[j][i];
                    g.i[i][j] = i <= j ? ai[i][j] : (gacc_t)(-ai[j][i]);
                }
            for (int k = 0; k < K; k++) g.ex[k] = ex[sc][k];
            g.n0m = n0m[sc]; g.n0e = n0e[sc];
            g_out.write(g);
        }
    }
}

static void prep_sc(hls::stream<gsc_t>& g_in, hls::stream<cst_t>& c_out) {
#pragma HLS INLINE off
    for (int sc = 0; sc < NSC; sc++) {
#pragma HLS PIPELINE II=PII
        gsc_t g = g_in.read();
        cst_t c;
        prep_one(g, c);
        c_out.write(c);
    }
}

#if WMMSE
static void engine(hls::stream<cst_t>& c_in, const ap_uint<10> niter, hls::stream<cmat>& c_out) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION operation instances=mul limit=EMUL
    static cst_t cst[NSC];
    static cmat Cs[NSC], Ts[NSC];
#pragma HLS AGGREGATE variable=cst
#pragma HLS AGGREGATE variable=Cs
#pragma HLS AGGREGATE variable=Ts
    const int total = (niter + 1) * NSC;
    for (int n = 0; n < total; n++) {
#pragma HLS LOOP_TRIPCOUNT min=384 max=14144 avg=1984
#pragma HLS PIPELINE II=EII
#pragma HLS DEPENDENCE variable=Cs inter RAW distance=64 true
#pragma HLS DEPENDENCE variable=Ts inter RAW distance=64 true
#pragma HLS DEPENDENCE variable=cst inter false
#pragma HLS ALLOCATION operation instances=mul limit=EMUL
        const int sc = n % NSC;
        const bool mode = n >= NSC;
        cst_t c;
        if (!mode) { c = c_in.read(); cst[sc] = c; }
        else c = cst[sc];
        cmat Cin = Cs[sc], Tin = Ts[sc];
        cmat Cout, Tout;
        pass(c, Cin, Tin, mode, Cout, Tout);
        Cs[sc] = Cout; Ts[sc] = Tout;
        if (n >= total - NSC) c_out.write(Cout);
    }
}
#else
static void engine(hls::stream<cst_t>& c_in, const ap_uint<10> niter, hls::stream<cmat>& c_out) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION operation instances=mul limit=EMUL
    for (int sc = 0; sc < NSC; sc++) {
#pragma HLS PIPELINE II=EII
        cst_t c = c_in.read();
        cmat Z, Cout, Tout;
        pass(c, Z, Z, false, Cout, Tout);
        c_out.write(Cout);
    }
}
#endif

static void wstage(hls::stream<cmat>& c_in, hls::stream<hgrp_t>& h_w, wout_t w_re[NSC][M][K], wout_t w_im[NSC][M][K]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION operation instances=mul limit=WMUL
    cmat C;
    for (int it = 0; it < NSC * M; it++) {
#pragma HLS PIPELINE II=AII
        const int sc = it / M, m = it % M;
        if (m == 0) C = c_in.read();
        hgrp_t h = h_w.read();
        for (int j = 0; j < K; j++) {
            ap_int<2 * BITS + 3> wr = 0, wi = 0;
            for (int k = 0; k < K; k++) {
                wr += h.r[k] * C.r[k][j] + h.i[k] * C.i[k][j];
                wi += h.r[k] * C.i[k][j] - h.i[k] * C.r[k][j];
            }
            ei s = -(C.e[j] - B + FO);
            if (s < -(WO + 1)) s = -(WO + 1);
            ap_int<64> tr = rshift<2 * BITS + 3>(wr, s), ti = rshift<2 * BITS + 3>(wi, s);
            w_re[sc][m][j] = tr > WLIM ? (wout_t)WLIM : (tr < -WLIM ? (wout_t)(-WLIM) : (wout_t)tr);
            w_im[sc][m][j] = ti > WLIM ? (wout_t)WLIM : (ti < -WLIM ? (wout_t)(-WLIM) : (wout_t)ti);
        }
    }
}

void classical(const mant_t mr[N_SC][K_USERS][M_ANT], const mant_t mi[N_SC][K_USERS][M_ANT], const ex_t ex[N_SC][K_USERS],
               const mant_t n0m[N_SC], const ex_t n0e[N_SC], const ap_uint<10> niter,
               wout_t w_re[N_SC][M_ANT][K_USERS], wout_t w_im[N_SC][M_ANT][K_USERS]) {
#pragma HLS DATAFLOW
#pragma HLS ARRAY_PARTITION variable=mr complete dim=2
#pragma HLS ARRAY_PARTITION variable=mi complete dim=2
#pragma HLS ARRAY_PARTITION variable=ex complete dim=2
#pragma HLS ARRAY_PARTITION variable=w_re complete dim=3
#pragma HLS ARRAY_PARTITION variable=w_im complete dim=3
    hls::stream<hgrp_t> h_w("h_w");
#pragma HLS STREAM variable=h_w depth=HW_DEPTH
    hls::stream<gsc_t> g_s("g_s");
#pragma HLS STREAM variable=g_s depth=2
    hls::stream<cst_t> c_s("c_s");
#pragma HLS STREAM variable=c_s depth=CS_DEPTH
    hls::stream<cmat> o_s("o_s");
#pragma HLS STREAM variable=o_s depth=2
    load_gram(mr, mi, ex, n0m, n0e, h_w, g_s);
    prep_sc(g_s, c_s);
    engine(c_s, niter, o_s);
    wstage(o_s, h_w, w_re, w_im);
}
