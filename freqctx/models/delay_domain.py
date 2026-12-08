"""Estimation dans le domaine des retards + precodeur par SC (phase 4, variante a).

Un seul modele, appris de bout en bout sur le debit, en deux parties :

1. Estimation sur TOUTE la bande, pour chaque utilisateur k (memes poids) :
     y_k  = LS sur ses N = F/K SC pilotes (peigne kronecker de Sionna : k, k+K, ...)
     g_k  = IDFT(y_k)                  N retards x M antennes      (fixe, sans parametre)
     token par retard t : [Re g_t, Im g_t (2M), log puissance] + position t
       -> Dense(De) -> 2 x [attention entre retards (softmax) + FFN]
       -> Dense(1) -> sigmoide = gain_t dans [0, 1], commun aux M antennes
     h_k  = DFT(gain * g_k) sur les F SC                            (fixe)
   Un gain entre 0 et 1 par retard = la forme du filtre de Wiener ; un trajet
   arrive avec le meme retard sur toutes les antennes, d'ou un gain commun.
   Option history=True (phase 4f) : chaque token de retard recoit en plus le
   log de sa puissance moyenne sur les sondages PRECEDENTS (profil des trajets,
   qui varie lentement) -- l'information que la borne genie connait d'avance.
   Le modele recoit alors call(h_ls, snr_db, aux=pdp), pdp [B, K, N].
   Option banded=True (dernier effort d'estimation) : au lieu d'un gain reel
   par retard, un filtre COMPLEXE sur les retards t-1, t, t+1 (commun aux
   antennes), pour recoller l'energie d'un trajet hors grille qui fuit sur ses
   voisins. Initialise comme le masque : centre 0,95, voisins 0.
   Option oversample=O (essai iii) : grille de retards O fois plus fine
   (O*N retards espaces de 54/O ns) : un trajet hors grille tombe plus pres
   d'un point, son energie fuit moins. Paire IDFT/DFT sur-echantillonnee,
   exacte aux SC pilotes quand tous les gains valent 1.
   Option max_taps=L : ne garder que les L premiers retards (en unites
   naturelles de 54 ns, plus les retards "negatifs" de garde) ; les autres,
   qui ne contiennent que du bruit, sont mis a zero d'office. Moins de tokens.
   Option angle_mask=True (variante b) : les antennes passent d'abord dans le
   domaine ANGULAIRE (DFT unitaire sur les M/2 antennes de chaque polarisation ;
   ordre Sionna : antennes 0..M/2-1 = polarisation 1, M/2..M-1 = polarisation 2),
   et le gain est appris par couple (retard, angle) : un trajet = un pic en
   (retard, direction), comme les estimateurs "beamspace".
2. Precodeur par SC : PerSCPrecoder (fenetre 1) applique a h_hat sur chaque SC.

Entree : h_ls [B, F, K, M] (LS lineaire du sondage), snr_db [B].
Sortie : W [B, F, M, K].
"""
import keras
import numpy as np
import tensorflow as tf

from models.per_sc import Block, PerSCPrecoder


class DelayEstimator(keras.layers.Layer):
    def __init__(self, num_sc, num_users, num_bs_ant, d=32, layers=2, heads=2, guard=4,
                 gain_bias_init=3.0, angle_mask=False, history=False, banded=False, oversample=1,
                 max_taps=None, mix="softmax", **kw):
        super().__init__(**kw)
        F, K, self.M = num_sc, num_users, num_bs_ant
        self.angle_mask, self.history, self.banded = angle_mask, history, banded
        half = num_bs_ant // 2
        u = np.exp(-2j * np.pi * np.outer(np.arange(half), np.arange(half)) / half) / np.sqrt(half)
        U = np.zeros((num_bs_ant, num_bs_ant), complex)
        U[:half, :half], U[half:, half:] = u, u                     # DFT par polarisation
        self.U = tf.constant(U, tf.complex64)
        self.N = N = F // K
        O = self.oversample = oversample
        n, t = np.arange(N), np.arange(O * N)
        t_signed = np.where(t < O * N - O * guard, t, t - O * N)   # quelques retards "negatifs"
        if max_taps is not None:                                   # retards utiles seulement
            t_signed = t_signed[t_signed < O * max_taps]
        self.T = T = len(t_signed)                                 # nombre de retards
        self.pilot_idx = tf.constant(np.stack([k + K * n for k in range(K)]), tf.int32)  # [K, N]
        idft = np.stack([np.exp(2j * np.pi * np.outer(t_signed, k + K * n) / (O * F)) / N
                         for k in range(K)])                       # [K, T retards, N pilotes]
        self.idft = tf.constant(idft, tf.complex64)
        self.dft = tf.constant(np.exp(-2j * np.pi * np.outer(np.arange(F), t_signed) / (O * F)) / O,
                               tf.complex64)                       # [F, T]
        self.embed = keras.layers.Dense(d)
        self.pos = keras.layers.Embedding(T, d)
        # mix (phase 12) : "softmax" (base), "linear" (attention lineaire, sans exponentielle),
        # "conv" (convolution sur 7 retards voisins + moyenne globale)
        self.mix = mix
        self.blocks = [Block(d, heads, "conv", attn=None) if mix == "conv" else Block(d, heads, "attention", attn=mix)
                       for _ in range(layers)]
        if banded:                          # [centre (sigmoide), centre Im, t-1 Re, Im, t+1 Re, Im]
            self.gain = keras.layers.Dense(6, kernel_initializer="zeros",
                                           bias_initializer=keras.initializers.Constant(
                                               [gain_bias_init, 0, 0, 0, 0, 0]))
        else:
            self.gain = keras.layers.Dense(num_bs_ant if angle_mask else 1,
                                           bias_initializer=keras.initializers.Constant(gain_bias_init))
        # gain_bias_init=3 -> gains initiaux ~0.95 : le modele part de l'estimation LS

    def delays(self, h_ls):
        """IDFT du LS du peigne de chaque utilisateur : [B, F, K, M] -> [B, K, N, M]."""
        B = tf.shape(h_ls)[0]
        hk = tf.transpose(h_ls, [0, 2, 1, 3])
        y = tf.gather(hk, tf.tile(self.pilot_idx[None], [B, 1, 1]), axis=2, batch_dims=2)
        return tf.einsum("ktn,bknm->bktm", self.idft, y)

    def call(self, h_ls, pdp=None):
        B = tf.shape(h_ls)[0]
        K, N = self.pilot_idx.shape[0], self.T                    # N = nombre de retards ici
        hk = tf.transpose(h_ls, [0, 2, 1, 3])                      # [B, K, F, M]
        y = tf.gather(hk, tf.tile(self.pilot_idx[None], [B, 1, 1]), axis=2, batch_dims=2)
        g = tf.einsum("ktn,bknm->bktm", self.idft, y)              # [B, K, N, M] retards
        if self.angle_mask:
            g = tf.matmul(g, self.U)                               # antennes -> angles
        p = tf.reduce_mean(tf.abs(g) ** 2, axis=-1, keepdims=True)
        parts = [tf.math.real(g), tf.math.imag(g), tf.math.log(p + 1e-9) / 10.0]
        if self.history:                                           # profil des sondages precedents
            parts.append(tf.math.log(pdp[..., None] + 1e-9) / 10.0)
        feats = tf.concat(parts, axis=-1)                          # [B, K, N, 2M+1(+1)]
        x = self.embed(tf.reshape(feats, [B * K, N, feats.shape[-1]])) + self.pos(tf.range(N))[None]
        for blk in self.blocks:
            x = blk(x)                                             # attention entre les N retards
        if self.banded:
            o = tf.reshape(self.gain(x), [B, K, N, 6])
            c0 = tf.complex(tf.sigmoid(o[..., 0]), o[..., 1])
            cm = tf.complex(o[..., 2], o[..., 3])                  # coefficient sur le retard t-1
            cp = tf.complex(o[..., 4], o[..., 5])                  # coefficient sur le retard t+1
            self.last_gain = tf.abs(c0)[..., None]
            g_hat = (c0[..., None] * g + cm[..., None] * tf.roll(g, 1, axis=2)
                     + cp[..., None] * tf.roll(g, -1, axis=2))
        else:
            gain = tf.sigmoid(self.gain(x))                        # [B*K, N, 1 ou M]
            G = gain.shape[-1]
            self.last_gain = tf.reshape(gain, [B, K, N, G])
            g_hat = g * tf.cast(tf.reshape(gain, [B, K, N, G]), g.dtype)
        if self.angle_mask:
            g_hat = tf.matmul(g_hat, self.U, adjoint_b=True)       # angles -> antennes
        h_hat = tf.einsum("ft,bktm->bfkm", self.dft, g_hat)        # [B, F, K, M]
        return h_hat


class WienerDelayEstimator(DelayEstimator):
    """(phase 12) Meme grille de retards, masque en FORMULE FERMEE, sans parametre appris :
    P(t) = puissance par retard (moyenne sur les antennes, lissee sur 3 retards voisins),
    s2 = niveau du bruit = mediane de P brute sur les retards (la plupart ne sont que du bruit),
    gain(t) = max(P(t) - kappa s2, 0) / P(t)  (Wiener avec un profil estime sur le tirage)."""

    def __init__(self, num_sc, num_users, num_bs_ant, kappa=1.0, oversample=2, guard=4, **kw):
        super().__init__(num_sc, num_users, num_bs_ant, layers=0, oversample=oversample, guard=guard, **kw)
        self.kappa = kappa

    def call(self, h_ls, pdp=None):
        g = self.delays(h_ls)                                      # [B, K, T, M]
        p = tf.reduce_mean(tf.abs(g) ** 2, axis=-1)                # [B, K, T]
        ps = (p + tf.roll(p, 1, axis=2) + tf.roll(p, -1, axis=2)) / 3.0
        s2 = tf.sort(p, axis=-1)[..., self.T // 2][..., None] / 0.959   # mediane -> moyenne (chi2, 2M ddl)
        gain = tf.nn.relu(ps - self.kappa * s2) / (ps + 1e-12)
        self.last_gain = gain[..., None]
        return tf.einsum("ft,bktm->bfkm", self.dft, g * tf.cast(gain, g.dtype)[..., None])


class DelayDomainPrecoder(keras.Model):
    def __init__(self, num_sc, num_users, num_bs_ant, est_d=32, est_layers=2, angle_mask=False,
                 history=False, banded=False, oversample=1, max_taps=None, precoder_arch="persc",
                 subband_rb=None, anchor_step=None, wiener_kappa=None, est_mix="softmax", **precoder_kw):
        """subband_rb (phase 7) : l'encodeur ne voit qu'une sous-bande de subband_rb RB a la fois
        (memes poids pour toutes les sous-bandes) ; None = toute la bande."""
        super().__init__()
        self.F, self.K, self.M = num_sc, num_users, num_bs_ant
        self.Fs = num_sc if subband_rb is None else 12 * subband_rb
        self.anchor_step = anchor_step
        if anchor_step:                          # precodeur calcule a 1 SC sur s (+ la derniere), W interpole
            anchors = np.unique(np.append(np.arange(0, num_sc, anchor_step), num_sc - 1))
            P = np.zeros((num_sc, len(anchors)), np.float32)       # interpolation lineaire fixe
            for f in range(num_sc):
                j = min(np.searchsorted(anchors, f, side="right") - 1, len(anchors) - 2)
                t = (f - anchors[j]) / (anchors[j + 1] - anchors[j])
                P[f, j], P[f, j + 1] = 1 - t, t
            self.anchors = tf.constant(anchors, tf.int32)
            self.interp = tf.constant(P, tf.complex64)
        assert num_sc % self.Fs == 0 and self.Fs % num_users == 0
        guard = min(4, max(1, self.Fs // num_users // 3))           # retards "negatifs" (4 sur toute la bande)
        self.estimator = DelayEstimator(self.Fs, num_users, num_bs_ant, d=est_d, layers=est_layers, guard=guard,
                                        angle_mask=angle_mask, history=history, banded=banded,
                                        oversample=oversample, max_taps=max_taps, mix=est_mix)
        if wiener_kappa is not None:                                # (phase 12) encodeur en formule fermee
            self.estimator = WienerDelayEstimator(self.Fs, num_users, num_bs_ant, kappa=wiener_kappa,
                                                  oversample=oversample, guard=guard)
        if precoder_arch == "persc":                                # tokens par utilisateur (phases 1-4)
            self.precoder = PerSCPrecoder(num_bs_ant, **precoder_kw)
        elif precoder_arch == "structured":                         # (phase 20) RZF deplie : (lambda, p) + NS ou TPE
            from models.structured_precoder import StructuredPrecoder
            self.precoder = StructuredPrecoder(num_bs_ant, **precoder_kw)
        else:                                                      # etat par paire (phases 5-6)
            from models.gram_precoder import GramPrecoder
            self.precoder = GramPrecoder(num_bs_ant, **precoder_kw)
        self.est_d, self.est_layers = est_d, est_layers

    def encode(self, h_ls, aux=None):
        """Representation par SC [B, F, K, M] ; sous-bandes traitees independamment."""
        if self.Fs == self.F:
            return self.estimator(h_ls, aux)
        B, S = tf.shape(h_ls)[0], self.F // self.Fs
        x = tf.reshape(h_ls, [B * S, self.Fs, self.K, self.M])    # le peigne reste aligne (Fs % K = 0)
        return tf.reshape(self.estimator(x, aux), [B, self.F, self.K, self.M])

    def call(self, h_ls, snr_db, aux=None):
        h_hat = self.encode(h_ls, aux)                             # [B, F, K, M]
        B = tf.shape(h_hat)[0]
        if self.anchor_step:
            A = self.anchors.shape[0]
            ha = tf.gather(h_hat, self.anchors, axis=1)            # [B, A, K, M]
            wa = tf.reshape(self.precoder(tf.reshape(ha, [B * A, self.K, self.M]), tf.repeat(snr_db, A)),
                            [B, A, self.M, self.K])
            w = tf.einsum("fa,bamk->bfmk", self.interp, wa)       # interpolation lineaire de W
            p = tf.reduce_sum(tf.abs(w) ** 2, axis=[2, 3], keepdims=True)
            return w / tf.cast(tf.sqrt(p), w.dtype)
        w = self.precoder(tf.reshape(h_hat, [B * self.F, self.K, self.M]),
                          tf.repeat(snr_db, self.F))
        return tf.reshape(w, [B, self.F, self.M, self.K])

    def macs_per_sc(self, K, fft=False):
        """Precodeur par SC + estimation (une fois par bande, ramenee par SC).
        fft=False : IDFT/DFT comptees comme produits de matrices (borne haute, convention
        des phases 4-8) ; fft=True : vraies FFT radix 2 (2 L log2 L MAC reelles pour une
        FFT complexe de taille L), IDFT sur la grille fine O*N, DFT sur O*F points."""
        N, d, M, L = self.Fs // self.K, self.est_d, self.M, self.est_layers
        T = self.estimator.T
        if fft:
            O = self.estimator.oversample
            f_len = lambda n: 2 * n * np.log2(n)
            fft = int((f_len(O * N) + f_len(O * self.Fs)) * M)
        else:
            fft = 4 * (T * N + self.Fs * T) * M                    # IDFT + DFT en matrices (borne haute)
        mixer = {"softmax": 3 * d * d + 2 * T * d,             # q, k, v + scores et somme sur T retards
                 "linear": 3 * d * d + 2 * d * d,              # sans softmax : q (k^T v), cout lineaire en T
                 "conv": d * d + 7 * d * d + d}.get(getattr(self.estimator, "mix", "softmax"))
        per_tok = (2 * M + 1) * d + L * (mixer + d * d + 4 * d * d) + d
        if isinstance(self.estimator, WienerDelayEstimator):
            per_tok = 4 * M + 4                                    # puissance, lissage, gain, produit
        est = K * (fft + T * per_tok)                              # par sous-bande
        prec = self.precoder.macs_per_sc(K)
        if self.anchor_step:                                       # ancres + interpolation (2 MK par SC)
            prec = prec * self.anchors.shape[0] // self.F + 2 * 4 * self.M * K
        return prec + est // self.Fs
