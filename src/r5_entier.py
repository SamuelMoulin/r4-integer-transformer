# r5_entier.py — moteur R4 (v1.0, figé) + deux options R5b, désactivées par défaut (comportement identique à R4).
#   ALTERNER  : dans les blocs impairs, les rôles des flux sont échangés (G écrit tantôt dans X2, tantôt dans X1) ;
#   LION_SYM  : divisions du moment de Lion tronquées vers zéro (au lieu d'un décalage qui arrondit vers −∞).
#   COEF_G    : coefficient entier n·2^−k par bloc sur la sortie de la branche G (R5c) ; inversion exacte conservée ;
#   ABLATION  : branches mises à zéro à l'évaluation, ex. {("G", 2), ("F", 3)} (R5c, jamais pendant l'entraînement).
# r4_entier.py — R4a : moteur d'apprentissage 100 % entier d'un petit transformer causal, depuis zéro.
# Aucun nombre flottant dans ce fichier : ni opération, ni constante, ni table (vérifié par analyse du code source et
# par un détecteur d'opérations). Initialisation, tables (exp2, ln 2), forward, rétropropagation, optimiseur, perte en bits.
#
# Représentation : toute grandeur réelle est un entier et un exposant, valeur = q · 2^e.
#   activations     q sur 14 bits (|q| ≤ 16383), exposant recalculé à chaque opération à partir du maximum courant
#                   (fonction déterministe des données : pas d'état, pas d'hystérésis, et le même calcul refait pendant la
#                   reconstruction réversible redonne exactement le même exposant) ;
#   flux résiduels  int64 à exposant fixe E_RES (additions exactes : condition de l'inversion bit à bit) ;
#   paramètres      maître int64 à exposant fixe E_MAS ; copie utilisée sur 14 bits, exposant tiré du maximum du maître ;
#   gradients       mantisse int64 + exposant par tenseur (FP) ;
#   Lion            moment dans un repère à exposant fixe par tenseur, recadré entre deux pas (bande [2^20, 2^40],
#                   cible 2^30), chaque recadrage journalisé.
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

B_Q = 14                       # bits des activations et poids utilisés
QMAX = (1 << B_Q) - 1
B_G = 13                       # bits des gradients avant un produit
E_RES = -24                    # exposant des flux résiduels
E_MAS = -30                    # exposant des maîtres
FB = 8                         # bits de fraction de l'argument des tables exp2
P_UN = 16383                   # probabilités d'attention : p ≈ q · 2^-14 (somme des lignes ≈ 16383)
ALTERNER = False               # R5b
LION_SYM = False               # R5b
COEF_G = None                  # R5c : liste de (n, k) par bloc, ou None
ABLATION = set()               # R5c : évaluation seulement

def _coef(x, j):
    if not COEF_G or COEF_G[j] == (1, 0): return x
    n, k = COEF_G[j]
    return (x * n + (1 << (k - 1))) >> k if k > 0 else x * n

def _coef_g(g, j):
    if not COEF_G or COEF_G[j] == (1, 0): return g
    n, k = COEF_G[j]
    return FP(g.m * n, g.e - k)

def _sh15(x):
    """x · 2^-15 : décalage arrondi vers −∞ (R4) ou, si LION_SYM, troncature vers zéro (symétrique)."""
    return torch.sign(x) * (x.abs() >> 15) if LION_SYM else x >> 15


# ---------------------------------------------------------------------------
# 0. Garde-fou et primitives entières
# ---------------------------------------------------------------------------
class FloatDetecte(RuntimeError):
    pass

class SansFloat(TorchDispatchMode):
    """Lève FloatDetecte si une opération reçoit ou produit un tenseur flottant ; compte les opérations."""
    def __init__(self):
        super().__init__(); self.n_ops = 0
    @staticmethod
    def _verifie(objs, quoi, func):
        for t in tree_flatten(objs)[0]:
            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
                raise FloatDetecte(f"{func} : tenseur {t.dtype} en {quoi}")
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self._verifie((args, kwargs), "entrée", func)
        out = func(*args, **kwargs)
        self._verifie(out, "sortie", func)
        self.n_ops += 1
        return out

def nb(t):
    """Nombre de bits du plus grand |t| (0 pour un tenseur nul)."""
    return int(t.abs().max()).bit_length() if t.numel() else 0

def decale(x, s):
    """x · 2^-s, arrondi au plus proche (s peut être négatif : décalage à gauche exact)."""
    if s <= 0: return x << (-s)
    if s >= 63: return torch.zeros_like(x)                       # |x| < 2^62 : arrondi à zéro
    return (x + (1 << (s - 1))) >> s

def imatmul(a, b):
    """int8 (M×K) @ int8 (K×N) -> int32, exact. GPU : torch._int_mm (formes bourrées de zéros) ; CPU : int32."""
    if a.is_cuda:
        M, K = a.shape; N = b.shape[1]
        pM, pK, pN = max(32, -(-M // 32) * 32) - M, (-K) % 32, (-N) % 32
        if pK: a = torch.cat([a, a.new_zeros(M, pK)], 1); b = torch.cat([b, b.new_zeros(pK, N)], 0)
        if pM: a = torch.cat([a, a.new_zeros(pM, a.shape[1])], 0)
        if pN: b = torch.cat([b, b.new_zeros(b.shape[0], pN)], 1)
        return torch._int_mm(a.contiguous(), b.contiguous())[:M, :N]
    return a.to(torch.int32) @ b.to(torch.int32)

def mm(a, b):
    """a (M×K) × b (K×N), entiers |·| ≤ 2^14 − 1 (int64) -> int64 exact, par quatre produits int8 × int8."""
    ah, al = (a >> 7).to(torch.int8), (a & 127).to(torch.int8)
    bh, bl = (b >> 7).to(torch.int8), (b & 127).to(torch.int8)
    hh, hl = imatmul(ah, bh).to(torch.int64), imatmul(ah, bl).to(torch.int64)
    lh, ll = imatmul(al, bh).to(torch.int64), imatmul(al, bl).to(torch.int64)
    return (hh << 14) + ((hl + lh) << 7) + ll

def mm27(a, b):
    """a (M×K) entier |a| < 2^27, b |·| ≤ 2^14 − 1 -> int64 exact : a = a_h · 2^14 + a_l, deux produits mm."""
    ah, al = a >> 14, a & ((1 << 14) - 1)
    return (mm(ah, b) << 14) + mm(al, b)

def longueur(t):
    """Longueur binaire élément par élément (t ≥ 0, int64)."""
    bl = torch.zeros_like(t); u = t
    for s in (32, 16, 8, 4, 2, 1):
        v = u >> s; ok = v > 0
        bl = bl + ok.to(torch.int64) * s; u = torch.where(ok, v, u)
    return bl + (u > 0).to(torch.int64)

def isqrt(n):
    """Racine carrée entière (plancher), int64, Newton depuis une puissance de 2 au-dessus."""
    y = torch.ones_like(n) << ((longueur(n) + 1) // 2)
    for _ in range(8):
        y = torch.clamp(torch.minimum(y, (y + n // y) // 2), min=1)
    y = y - (y * y > n).to(torch.int64)
    return y + ((y + 1) * (y + 1) <= n).to(torch.int64)

def ilog2_q16(x):
    """log2(x) en Q16 pour x ≥ 1 (int64) : partie entière par la longueur binaire, fraction par élévations au carré."""
    n = longueur(x) - 1
    y = torch.where(n >= 30, x >> torch.clamp(n - 30, min=0), x << torch.clamp(30 - n, min=0))   # y ∈ [2^30, 2^31)
    fr = torch.zeros_like(x)
    for _ in range(16):
        y = (y * y) >> 30
        g = y >= (1 << 31)
        fr = (fr << 1) + g.to(torch.int64); y = torch.where(g, y >> 1, y)
    return (n << 16) + fr


# ---------------------------------------------------------------------------
# 1. Constantes entières, calculées en entiers (entiers Python exacts)
# ---------------------------------------------------------------------------
def _isqrt_py(n):
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x: return x
        x = y

def table_exp2(fb=FB, bits=16, n_ent=18):
    """T[i] = arrondi(2^bits · 2^(−i / 2^fb)), i < n_ent · 2^fb, suivi d'un 0. Racines carrées successives de 1/2 en Q62."""
    Q = 62; r = [0] * (fb + 1); r[0] = 1 << (Q - 1)                # r[k] = 2^(−2^−k) · 2^62 ; r[0] = 1/2
    for k in range(1, fb + 1): r[k] = _isqrt_py(r[k - 1] << Q)
    f = []
    for j in range(1 << fb):                                       # 2^(−j / 2^fb) = Π r[fb − b] sur les bits b de j
        acc = 1 << Q
        for b in range(fb):
            if (j >> b) & 1: acc = (acc * r[fb - b] + (1 << (Q - 1))) >> Q
        f.append(acc)
    T = []
    for n in range(n_ent):
        s = Q - bits + n
        for j in range(1 << fb): T.append((f[j] + (1 << (s - 1))) >> s)
    T.append(0)
    return torch.tensor(T, dtype=torch.int64)

def ln2_q30():
    """ln 2 = Σ 1 / (k · 2^k), en Q30 (somme en Q80)."""
    s = sum((1 << 80) // (k << k) for k in range(1, 81))
    return (s + (1 << 49)) >> 50

TAB = table_exp2()                       # 16 bits (R4a)
TAB30 = table_exp2(bits=30, n_ent=32)    # 30 bits (R4a-bis) : probabilités jusqu'à 2^-32
P_FINES = True                           # True (R4a-bis) : softmax sur la table 30 bits, dérivée de l'attention avec les
                                         # probabilités sur 30 bits, gradients sur 26 bits dans les produits de la
                                         # rétropropagation (deux morceaux) ; False : comportement R4a
_TABS = {}
def tab(dev, fines=False):
    if (dev, fines) not in _TABS: _TABS[(dev, fines)] = (TAB30 if fines else TAB).to(dev)
    return _TABS[(dev, fines)]
LN2 = ln2_q30()


# ---------------------------------------------------------------------------
# 2. Gestionnaire d'échelles (composant indépendant) et nombres à exposant
# ---------------------------------------------------------------------------
class Q:
    """Tenseur quantifié : q entier (|q| ≤ 16383), valeur q · 2^e."""
    __slots__ = ("q", "e")
    def __init__(self, q, e): self.q, self.e = q, int(e)

class FP:
    """Gradient : mantisse int64, valeur m · 2^e."""
    __slots__ = ("m", "e")
    def __init__(self, m, e): self.m, self.e = m, int(e)

class Echelles:
    """Cadre chaque tenseur sur 14 bits à partir de son maximum. Journal : exposant de chaque tenseur nommé à chaque pas,
    changements d'un pas à l'autre, écrêtages (arrondi qui atteint 2^14), tenseurs nuls, plus grand flux résiduel.
    En mode vérification (reconstruction réversible), compare chaque exposant à celui du forward et compte les écarts."""
    def __init__(self):
        self.courant, self.precedent, self.ref = {}, {}, None
        self.changements, self.historique = {}, []
        self.ecretages = self.nuls = self.ecarts = self.verifies = 0
        self.bits_max = 0; self.pas = 0
        self.rec_ok = self.rec_ko = 0          # reconstructions de x0 au bit près / ratées (contrôle à chaque pas)
    def nouveau_pas(self):
        if self.courant:
            for n, e in self.courant.items():
                if n in self.precedent and self.precedent[n] != e: self.changements[n] = self.changements.get(n, 0) + 1
            self.historique.append(dict(self.courant)); self.precedent = self.courant
        self.courant = {}; self.pas += 1
    def verifier(self, actif):
        self.ref = dict(self.courant) if actif else None
    def cadrer(self, nom, acc, e, bits=B_Q):
        b = nb(acc); self.bits_max = max(self.bits_max, b)
        if b >= 62: raise OverflowError(f"{nom} : {b} bits")
        if b == 0:
            self.nuls += 1; q, e2 = acc, e
        else:
            s = b - bits; q = decale(acc, s); e2 = e + s
            if nb(q) > bits:
                self.ecretages += int((q.abs() > (1 << bits) - 1).sum()); q = torch.clamp(q, -(1 << bits) + 1, (1 << bits) - 1)
        if self.ref is not None:
            self.verifies += 1
            if self.ref.get(nom) != e2: self.ecarts += 1
        else:
            self.courant[nom] = e2
        return Q(q, e2)

def norm(x, bits):
    s = nb(x.m) - bits
    if s <= 0: return x
    return FP(decale(x.m, s), x.e + s)

def plus(a, b):
    if a is None: return b
    if b is None: return a
    a, b = norm(a, 40), norm(b, 40); e = max(a.e, b.e)
    return FP(decale(a.m, e - a.e) + decale(b.m, e - b.e), e)

def aligner(fps):
    """Liste de FP -> mantisses au même exposant (le plus grand)."""
    fps = [norm(f, 40) for f in fps]; e = max(f.e for f in fps)
    return [decale(f.m, e - f.e) for f in fps], e

def vers_res(acc, e):
    """Valeur acc · 2^e -> entier du flux résiduel (exposant E_RES)."""
    return decale(acc, E_RES - e)


# ---------------------------------------------------------------------------
# 3. Paramètres : initialisation entière (splitmix64), maîtres, copies utilisées
# ---------------------------------------------------------------------------
_M64 = 1 << 64
def _s64(c): return c - _M64 if c >= (1 << 63) else c
_K1, _K2, _K3 = _s64(0x9E3779B97F4A7C15), _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)
def _shr(z, n): return (z >> n) & ((1 << (64 - n)) - 1)
def melange(z):
    z = z + _K1
    z = (z ^ _shr(z, 30)) * _K2
    z = (z ^ _shr(z, 27)) * _K3
    return z ^ _shr(z, 31)

def ident(nom):
    return sum((i + 1) * 131 * ord(c) for i, c in enumerate(nom)) % 1_000_003

def alea(n, graine, flux, dev):
    """n entiers pseudo-aléatoires sur 31 bits, compteur (graine, flux, indice)."""
    base = melange(torch.tensor([graine * 1_000_003 + flux * 7_919], dtype=torch.int64, device=dev))
    return _shr(melange(base + torch.arange(n, dtype=torch.int64, device=dev)), 33)

def uniforme(forme, num, den, graine, nom, dev):
    """Uniforme entier sur [−a, a], a = √(3 · num / den) · 2^30 (écart type √(num/den)), en unités des maîtres."""
    a = _isqrt_py((3 << 60) * num // den); n = 1
    for d in forme: n *= d
    u = alea(n, graine, ident(nom), dev)
    return (((u * (2 * a + 1)) >> 31) - a).view(*forme)

def config(V=256, d=256, nh=4, L=4, dff=1024, Tmax=128):
    hd = d // nh
    assert hd & (hd - 1) == 0 and (hd.bit_length() - 1) % 2 == 0, "hd doit être une puissance de 4 (1/√hd exact)"
    return dict(V=V, d=d, nh=nh, hd=hd, L=L, dff=dff, Tmax=Tmax, sh_att=(hd.bit_length() - 1) // 2)

def initialiser(cfg, graine=0, dev="cpu"):
    """Maîtres int64 (exposant E_MAS). Écarts types : plongements 1 (position 1/4), linéaires 1/√entrée,
    projections de sortie 1/√(entrée · 2L), tête 1/√d ; gains 1."""
    V, d, L, dff, T = cfg["V"], cfg["d"], cfg["L"], cfg["dff"], cfg["Tmax"]
    P = {}
    def u(nom, forme, num, den): P[nom] = uniforme(forme, num, den, graine, nom, dev)
    u("tok", (V, d), 1, 1); u("pos", (T, d), 1, 16)
    for i in range(L):
        for n in ("q", "k", "v"): u(f"{i}.{n}", (d, d), 1, d)
        u(f"{i}.o", (d, d), 1, d * 2 * L)
        u(f"{i}.up", (d, dff), 1, d); u(f"{i}.down", (dff, d), 1, dff * 2 * L)
        P[f"{i}.g1"] = torch.full((d,), 1 << 30, dtype=torch.int64, device=dev)
        P[f"{i}.g2"] = torch.full((d,), 1 << 30, dtype=torch.int64, device=dev)
    P["gf"] = torch.full((d,), 1 << 30, dtype=torch.int64, device=dev)
    u("head", (d, V), 1, d)
    return P

def utilises(P, ech):
    """Copies utilisées : maître ramené sur 14 bits, exposant tiré de son maximum (journalisé sous « w.<nom> »)."""
    return {n: ech.cadrer("w." + n, m, E_MAS) for n, m in P.items()}


# ---------------------------------------------------------------------------
# 4. Forward entier
# ---------------------------------------------------------------------------
def contexte(B, T, dev):
    s = torch.arange(B * T, device=dev)
    meme = (s[:, None] // T) == (s[None, :] // T)
    return dict(B=B, T=T, masque=meme & (s[None, :] <= s[:, None]), pos=s % T)

def rms_avant(x, G, ech, nom):
    """h = G ⊙ x / rms(x). x : flux résiduel int64. Sauve x̂ en Q24, rms et le décalage d'entrée."""
    H = x.shape[-1]
    s0 = max(0, nb(x) - 24); xs = decale(x, s0)
    r = isqrt((xs * xs).sum(-1, keepdim=True) // H + 1)
    n24 = (xs << 24) // r                                           # x̂ · 2^24, |x̂| ≤ √H
    h = ech.cadrer(nom, decale(n24, 10) * G.q, G.e - 14)
    return h, (n24, r, s0)

def attention_avant(q, k, v, cfg, ctx, ech, nom):
    """Softmax en base 2 : p ∝ 2^(q·k / √hd). Toutes les séquences du lot en une matrice, masque bloc-causal."""
    nh, hd = cfg["nh"], cfg["hd"]; M = ctx["masque"]
    eS = q.e + k.e - cfg["sh_att"]
    ps, p30s, outs = [], [], []; Tb = tab(q.q.device, P_FINES)
    for h in range(nh):
        sl = slice(h * hd, (h + 1) * hd)
        S = mm(q.q[:, sl], k.q[:, sl].t().contiguous())
        S = torch.where(M, S, torch.full_like(S, -(1 << 60)))
        dlt = torch.clamp(S.max(-1, keepdim=True).values - S, max=1 << 40)
        di = torch.clamp(decale(dlt, -FB - eS), max=Tb.numel() - 1)
        ex = torch.where(M, Tb[di], torch.zeros_like(S))
        tot = ex.sum(-1, keepdim=True)
        p = (ex * P_UN + tot // 2) // tot                           # forward : p sur 14 bits (produit avec v)
        outs.append(mm(p, v.q[:, sl])); ps.append(p)
        p30s.append(((ex << 30) + tot // 2) // tot if P_FINES else None)   # dérivée : p sur 30 bits
    a = ech.cadrer(nom + ".a", torch.cat(outs, -1), v.e - 14)
    return a, (ps, p30s)

def branche_F(U, j, x, cfg, ctx, ech, M=None):
    """RMSNorm + attention + o. Renvoie la contribution au flux résiduel (int64, E_RES)."""
    p_ = f"{j}.F"
    h, sv = rms_avant(x, U[f"{j}.g1"], ech, p_ + ".h")
    q = ech.cadrer(p_ + ".q", mm(h.q, U[f"{j}.q"].q), h.e + U[f"{j}.q"].e)
    k = ech.cadrer(p_ + ".k", mm(h.q, U[f"{j}.k"].q), h.e + U[f"{j}.k"].e)
    v = ech.cadrer(p_ + ".v", mm(h.q, U[f"{j}.v"].q), h.e + U[f"{j}.v"].e)
    a, (ps, p30s) = attention_avant(q, k, v, cfg, ctx, ech, p_)
    out = vers_res(mm(a.q, U[f"{j}.o"].q), a.e + U[f"{j}.o"].e)
    if ("F", j) in ABLATION: out = torch.zeros_like(out)
    if M is not None: M.update(x=x, sv=sv, h=h, q=q, k=k, v=v, p=ps, p30=p30s, a=a, out=out)
    return out

def branche_G(U, j, x, cfg, ctx, ech, M=None):
    """RMSNorm + up + ReLU + down."""
    p_ = f"{j}.G"
    h, sv = rms_avant(x, U[f"{j}.g2"], ech, p_ + ".h")
    u = ech.cadrer(p_ + ".u", mm(h.q, U[f"{j}.up"].q), h.e + U[f"{j}.up"].e)
    r = Q(torch.clamp(u.q, min=0), u.e)
    out = _coef(vers_res(mm(r.q, U[f"{j}.down"].q), r.e + U[f"{j}.down"].e), j)
    if ("G", j) in ABLATION: out = torch.zeros_like(out)
    if M is not None: M.update(x=x, sv=sv, h=h, u=u, r=r, out=out)
    return out

def plonger(U, ids, ctx):
    t, p = U["tok"], U["pos"]
    return vers_res(t.q[ids.reshape(-1)], t.e) + vers_res(p.q[ctx["pos"]], p.e)

def avant(U, ids, cfg, ech, mode="rev", stocker=True):
    """ids (B, T). mode « rev » : deux flux, Y1 = X1 + F(X2), Y2 = X2 + G(Y1) ; « std » : x += F(x) ; x += G(x).
    Renvoie les logits (int64, exposant eL) et l'état (sorties, et états des blocs si stocker)."""
    B, T = ids.shape; ctx = contexte(B, T, ids.device)
    x0 = plonger(U, ids, ctx); mem = []
    if mode == "rev":
        X1, X2 = x0, x0.clone()
        for j in range(cfg["L"]):
            Mf, Mg = ({}, {}) if stocker else (None, None)
            if ALTERNER and j % 2: X1, X2 = X2, X1                    # bloc impair : rôles des flux échangés
            X1 = X1 + branche_F(U, j, X2, cfg, ctx, ech, Mf)
            X2 = X2 + branche_G(U, j, X1, cfg, ctx, ech, Mg)
            if ALTERNER and j % 2: X1, X2 = X2, X1
            mem.append((Mf, Mg))
        xf = (X1 + X2) >> 1
    else:
        x = x0; X1 = X2 = None
        for j in range(cfg["L"]):
            Mf, Mg = {}, {}
            x = x + branche_F(U, j, x, cfg, ctx, ech, Mf)
            x = x + branche_G(U, j, x, cfg, ctx, ech, Mg)
            mem.append((Mf, Mg))
        xf = x
    hf, sv = rms_avant(xf, U["gf"], ech, "f.h")
    Lg = mm(hf.q, U["head"].q); eL = hf.e + U["head"].e
    ech.bits_max = max(ech.bits_max, nb(xf))
    return Lg, eL, dict(ids=ids, ctx=ctx, x0=x0, X1=X1, X2=X2, xf=xf, hf=hf, svf=sv, mem=mem, mode=mode)

def inverser(U, X1, X2, cfg, ctx, ech):
    """Remonte la pile réversible : X2 = Y2 − G(Y1) ; X1 = Y1 − F(X2)."""
    for j in reversed(range(cfg["L"])):
        if ALTERNER and j % 2: X1, X2 = X2, X1
        X2 = X2 - branche_G(U, j, X1, cfg, ctx, ech)
        X1 = X1 - branche_F(U, j, X2, cfg, ctx, ech)
        if ALTERNER and j % 2: X1, X2 = X2, X1
    return X1, X2


# ---------------------------------------------------------------------------
# 5. Perte (bits par octet) et son gradient
# ---------------------------------------------------------------------------
def perte(Lg, eL, cibles, poids=None):
    """Entropie croisée en base 2 : L = −log2 softmax2(z)_y ; dL/dz = p − 1_y (moyenne sur les positions).
    Renvoie (gradient FP, somme des pertes en Q16, nombre de positions). poids (booléens) : positions notées seulement
    (évaluation ; le gradient renvoyé reste celui de toutes les positions)."""
    c = cibles.reshape(-1); n = c.numel(); Tb = tab(Lg.device, P_FINES); bp = 30 if P_FINES else 16
    dlt = torch.clamp(Lg.max(-1, keepdim=True).values - Lg, max=1 << 40)
    di = torch.clamp(decale(dlt, -FB - eL), max=Tb.numel() - 1)
    ex = Tb[di]; tot = ex.sum(-1, keepdim=True)
    p = ((ex << bp) + tot // 2) // tot
    rg = torch.arange(n, device=Lg.device)
    Lq = (di[rg, c] << (16 - FB)) + ilog2_q16(tot.view(-1)) - (bp << 16)
    if poids is not None:
        pw = poids.reshape(-1); Lq = Lq[pw]; ok = int((Lg.argmax(-1) == c)[pw].sum()); m_ = int(pw.sum())
    else:
        ok = int((Lg.argmax(-1) == c).sum()); m_ = n
    p[rg, c] -= 1 << bp
    if n & (n - 1) == 0: g = FP(p, -bp - (n.bit_length() - 1))
    else: g = FP((p << (54 - bp)) // n, -54)
    perte.derniere = (int(Lq.sum()), m_, ok)
    return g, int(Lq.sum()), m_


# ---------------------------------------------------------------------------
# 6. Rétropropagation entière (gradients de tous les paramètres)
# ---------------------------------------------------------------------------
def masque(g, mk):
    return FP(torch.where(mk, g.m, torch.zeros_like(g.m)), g.e)

def ajoute(grads, nom, g):
    grads[nom] = plus(grads.get(nom), g)

def lin_arriere(g, x, W, nom, grads):
    """y = x · W (valeurs). dL/dx = g · Wᵀ ; dL/dW = xᵀ · g."""
    if P_FINES:                                                     # R4a-bis : mantisse de 26 bits (deux morceaux)
        g = norm(g, 26)
        ajoute(grads, nom, FP(mm27(g.m.t().contiguous(), x.q).t().contiguous(), x.e + g.e))
        return FP(mm27(g.m, W.q.t().contiguous()), g.e + W.e)
    g = norm(g, B_G)
    ajoute(grads, nom, FP(mm(x.q.t().contiguous(), g.m), x.e + g.e))
    return FP(mm(g.m, W.q.t().contiguous()), g.e + W.e)

def rms_arriere(g, sv, G, nom, grads):
    """h = G ⊙ x̂, x̂ = x / rms : dG = Σ g ⊙ x̂ ; dx = [a − x̂ · moy(a ⊙ x̂)] / rms, a = g ⊙ G."""
    n24, r, s0 = sv; H = n24.shape[-1]
    g20 = norm(g, 20)
    ajoute(grads, nom, FP((g20.m * n24).sum(0), g20.e - 24))
    a = norm(FP(g20.m * G.q, g20.e + G.e), 24)
    c = norm(FP((a.m * n24).sum(-1, keepdim=True) // H, a.e - 24), 30)
    br = norm(plus(a, FP(-(n24 * c.m), c.e - 24)), 30)
    return FP((br.m << 30) // r, br.e - 30 - s0 - E_RES)

def attention_arriere(ga, M, cfg, ctx):
    nh, hd = cfg["nh"], cfg["hd"]
    q, k, v, ps, p30s = M["q"], M["k"], M["v"], M["p"], M.get("p30")
    g = norm(ga, 26 if P_FINES else B_G)
    gq, gk, gv = [], [], []
    for h in range(nh):
        sl = slice(h * hd, (h + 1) * hd); p = ps[h]; gh = g.m[:, sl].contiguous()
        if P_FINES: gv.append(FP(mm27(gh.t().contiguous(), p).t().contiguous(), g.e - 14))
        else: gv.append(FP(mm(p.t().contiguous(), gh), g.e - 14))
        if p30s is None or p30s[h] is None:                         # R4a : p sur 14 bits
            gp = norm(FP(mm(gh, v.q[:, sl].t().contiguous()), g.e + v.e), 30)
            s = (p * gp.m).sum(-1, keepdim=True)
            gz = norm(FP(p * ((gp.m << 14) - s), gp.e - 28), 30)   # p ⊙ (gp − Σ p·gp), dérivée de softmax2 sans ln 2
        else:                                                       # R4a-bis : p sur 30 bits (les petites probabilités comptent)
            p3 = p30s[h]
            gp = norm(FP(mm27(gh, v.q[:, sl].t().contiguous()), g.e + v.e), 20)
            s = (p3 * gp.m).sum(-1, keepdim=True)                   # ≤ 2^50
            inner = norm(FP((gp.m << 30) - s, gp.e - 30), 30)       # gp − Σ p·gp, exact avant arrondi
            gz = norm(FP(p3 * inner.m, inner.e - 30), 30)
        if p30s is None or p30s[h] is None:
            gS = norm(FP(gz.m * LN2, gz.e - 30 - cfg["sh_att"]), B_G)  # × ln 2 / √hd
            prod = mm
        else:                                                       # R4a-bis : dS sur 26 bits (queue des petites valeurs)
            gS = norm(FP(gz.m * LN2, gz.e - 30 - cfg["sh_att"]), 26); prod = mm27
        gq.append(FP(prod(gS.m, k.q[:, sl].contiguous()), gS.e + k.e))
        gk.append(FP(prod(gS.m.t().contiguous(), q.q[:, sl].contiguous()), gS.e + q.e))
    cat = lambda fs: (lambda me: FP(torch.cat(me[0], -1), me[1]))(aligner(fs))
    return cat(gq), cat(gk), cat(gv)

def arriere_F(U, j, M, g, cfg, ctx, grads):
    ga = lin_arriere(g, M["a"], U[f"{j}.o"], f"{j}.o", grads)
    gq, gk, gv = attention_arriere(ga, M, cfg, ctx)
    gh = plus(plus(lin_arriere(gq, M["h"], U[f"{j}.q"], f"{j}.q", grads),
                   lin_arriere(gk, M["h"], U[f"{j}.k"], f"{j}.k", grads)),
              lin_arriere(gv, M["h"], U[f"{j}.v"], f"{j}.v", grads))
    return rms_arriere(gh, M["sv"], U[f"{j}.g1"], f"{j}.g1", grads)

def arriere_G(U, j, M, g, cfg, ctx, grads):
    gr = lin_arriere(g, M["r"], U[f"{j}.down"], f"{j}.down", grads)
    gu = masque(gr, M["u"].q > 0)
    gh = lin_arriere(gu, M["h"], U[f"{j}.up"], f"{j}.up", grads)
    return rms_arriere(gh, M["sv"], U[f"{j}.g2"], f"{j}.g2", grads)

def arriere(U, etat, gL, cfg, ech=None, reconstruire=False):
    """Gradients FP de tous les paramètres. reconstruire=True (mode rev) : aucun état de bloc stocké, chaque bloc est
    inversé depuis sa sortie puis recalculé ; ech en mode vérification compare alors chaque exposant à celui du forward."""
    grads = {}; ctx = etat["ctx"]
    gxf = lin_arriere(gL, etat["hf"], U["head"], "head", grads)
    gxf = rms_arriere(gxf, etat["svf"], U["gf"], "gf", grads)
    if etat["mode"] == "rev":
        g1, g2 = FP(gxf.m, gxf.e - 1), FP(gxf.m.clone(), gxf.e - 1)  # xf = (X1 + X2) / 2
        Y1, Y2 = etat["X1"], etat["X2"]
        if reconstruire: ech.verifier(True)
        for j in reversed(range(cfg["L"])):
            sw = ALTERNER and j % 2
            if sw: Y1, Y2 = Y2, Y1; g1, g2 = g2, g1
            if reconstruire:
                Mg = {}; X2 = Y2 - branche_G(U, j, Y1, cfg, ctx, ech, Mg)
                Mf = {}; X1 = Y1 - branche_F(U, j, X2, cfg, ctx, ech, Mf)
            else:
                Mf, Mg = etat["mem"][j]
            g1 = plus(g1, arriere_G(U, j, Mg, _coef_g(g2, j), cfg, ctx, grads))  # Y2 = X2 + c·G(Y1)
            g2 = plus(g2, arriere_F(U, j, Mf, g1, cfg, ctx, grads))  # Y1 = X1 + F(X2)
            if reconstruire: Y1, Y2 = X1, X2
            if sw: Y1, Y2 = Y2, Y1; g1, g2 = g2, g1
        if reconstruire:
            ech.verifier(False); etat["x0_rec"] = (Y1, Y2)
            if torch.equal(Y1, etat["x0"]) and torch.equal(Y2, etat["x0"]): ech.rec_ok += 1
            else: ech.rec_ko += 1
        g0 = plus(g1, g2)
    else:
        g0 = gxf
        for j in reversed(range(cfg["L"])):
            Mf, Mg = etat["mem"][j]
            g0 = plus(g0, arriere_G(U, j, Mg, _coef_g(g0, j), cfg, ctx, grads))
            g0 = plus(g0, arriere_F(U, j, Mf, g0, cfg, ctx, grads))
    g0 = norm(g0, 40); ids = etat["ids"].reshape(-1)
    grads["tok"] = FP(torch.zeros(U["tok"].q.shape, dtype=torch.int64, device=ids.device).index_add_(0, ids, g0.m), g0.e)
    gp = torch.zeros(U["pos"].q.shape, dtype=torch.int64, device=ids.device)
    grads["pos"] = FP(gp.index_add_(0, ctx["pos"], g0.m), g0.e)
    return grads


# ---------------------------------------------------------------------------
# 7. Lion entier, repère recadré entre les pas
# ---------------------------------------------------------------------------
class Lion:
    """c = β1·m + (1−β1)·g ; maître −= pas·signe(c) [+ décroissance : maître −= maître · 2^−kd] ; m = β2·m + (1−β2)·g.
    β en Q15. Pas en valeur : 2^pas_log2 (maîtres à 2^−30). Moment de chaque tenseur dans un repère d'exposant E fixe
    pendant un pas ; après le pas, si ses bits sortent de [20, 40], le repère est décalé pour revenir à 30 bits
    (le moment est converti par décalage arrondi) et l'événement est journalisé."""
    def __init__(self, P, pas_log2=-10, b1=29491, b2=32440, kd=None, bas=20, haut=40, cible=30):
        self.P, self.b1, self.b2, self.kd = P, b1, b2, kd
        self.pas = 1 << (pas_log2 - E_MAS); self.etat = {}; self.journal = []; self.n = 0
        self.bas, self.haut, self.cible = bas, haut, cible
    def vers_repere(self, g, E):
        s = E - g.e
        if s >= 0: return torch.clamp(decale(g.m, s), -(1 << 46), 1 << 46)
        lim = 46 + s
        if lim < 0: return torch.sign(g.m) << 46
        return torch.clamp(g.m, -(1 << lim), 1 << lim) << (-s)
    def pas_(self, grads):
        self.n += 1
        for nom, g in grads.items():
            if nom not in self.etat:
                if nb(g.m) == 0: continue
                self.etat[nom] = [torch.zeros_like(g.m), g.e + nb(g.m) - self.cible]
            mom, E = self.etat[nom]
            gm = self.vers_repere(g, E)
            c = _sh15(self.b1 * mom + (32768 - self.b1) * gm)
            if self.kd is not None: self.P[nom] -= decale(self.P[nom], self.kd)
            self.P[nom] -= self.pas * torch.sign(c)
            mom = _sh15(self.b2 * mom + (32768 - self.b2) * gm)
            b = max(nb(mom), nb(gm))
            if b > self.haut or 0 < b < self.bas:
                k = b - self.cible; mom = decale(mom, k)
                self.journal.append((self.n, nom, E, E + k, b)); E += k
            self.etat[nom] = [mom, E]


# ---------------------------------------------------------------------------
# 8. Données, pas d'apprentissage, évaluation, génération (entiers)
# ---------------------------------------------------------------------------
def lot(donnees, B, T, graine, pas, dev):
    """B fenêtres de T + 1 octets à des positions pseudo-aléatoires (compteur graine, pas)."""
    n = donnees.numel() - T - 1
    off = alea(B, graine, 1_000 + pas, dev) % n
    idx = off[:, None] + torch.arange(T + 1, device=dev)[None, :]
    w = donnees.to(dev)[idx]
    return w[:, :-1].contiguous(), w[:, 1:].contiguous()

def pas_apprentissage(P, opt, ids, cibles, cfg, ech, mode="rev", reconstruire=True):
    ech.nouveau_pas()
    U = utilises(P, ech)
    Lg, eL, etat = avant(U, ids, cfg, ech, mode, stocker=not (mode == "rev" and reconstruire))
    gL, Lq, n = perte(Lg, eL, cibles)
    grads = arriere(U, etat, gL, cfg, ech, reconstruire=(mode == "rev" and reconstruire))
    opt.pas_(grads)
    return Lq, n, grads, U, etat

def evaluer(P, donnees, cfg, mode="rev", B=8):
    """Somme des pertes (bits, Q16), nombre de positions et prédictions exactes (argmax) sur des fenêtres consécutives."""
    ech = Echelles(); U = utilises(P, ech); T = cfg["Tmax"]; dev = P["tok"].device
    n = (donnees.numel() - 1) // T; tot = cnt = ok = 0
    for i in range(0, n, B):
        st = torch.arange(i, min(i + B, n), device=dev) * T
        idx = st[:, None] + torch.arange(T + 1, device=dev)[None, :]
        w = donnees.to(dev)[idx]
        Lg, eL, _ = avant(U, w[:, :-1].contiguous(), cfg, ech, mode, stocker=False)
        _, Lq, m = perte(Lg, eL, w[:, 1:])
        tot += Lq; cnt += m; ok += int((Lg.argmax(-1) == w[:, 1:].reshape(-1)).sum())
    return tot, cnt, ok

def evaluer_glissant(P, donnees, cfg, mode="rev", B=8, pas_f=None):
    """Fenêtres de Tmax octets avançant de Tmax/2 : la première note toutes ses positions, les suivantes seulement leur
    seconde moitié, si bien que chaque octet est noté une fois et, hors du début du texte, avec ≥ Tmax/2 octets de contexte.
    Renvoie (somme des pertes Q16, positions, prédictions exactes)."""
    ech = Echelles(); U = utilises(P, ech); T = cfg["Tmax"]; dev = P["tok"].device
    pas_f = pas_f or T // 2; N = donnees.numel()
    debuts = list(range(0, N - T, pas_f))
    if debuts[-1] + T < N - 1: debuts.append(N - 1 - T)
    tot = cnt = ok = 0; deja = 0
    for i in range(0, len(debuts), B):
        st = torch.tensor(debuts[i:i + B], device=dev)
        idx = st[:, None] + torch.arange(T + 1, device=dev)[None, :]
        w = donnees.to(dev)[idx]
        cible_pos = idx[:, 1:]; poids = torch.zeros_like(cible_pos, dtype=torch.bool)
        for b, d0 in enumerate(debuts[i:i + B]):
            poids[b] = cible_pos[b] > deja; deja = d0 + T          # chaque cible notée une seule fois
        Lg, eL, _ = avant(U, w[:, :-1].contiguous(), cfg, ech, mode, stocker=False)
        _, Lq, m = perte(Lg, eL, w[:, 1:], poids); tot += Lq; cnt += m; ok += perte.derniere[2]
    return tot, cnt, ok

def generer(P, debut, n, cfg, mode="rev"):
    """Glouton (argmax entier), fenêtre glissante de Tmax octets."""
    ech = Echelles(); U = utilises(P, ech); dev = P["tok"].device
    seq = list(debut)
    for _ in range(n):
        ctxt = torch.tensor(seq[-cfg["Tmax"]:], dtype=torch.int64, device=dev)[None]
        Lg, eL, _ = avant(U, ctxt, cfg, ech, mode, stocker=False)
        seq.append(int(Lg[-1].argmax()))
    return bytes(seq[len(debut):])

def empreinte(P):
    import hashlib
    h = hashlib.sha256()
    for n in sorted(P): h.update(n.encode()); h.update(P[n].cpu().numpy().tobytes())
    return h.hexdigest()[:16]
