# r5_jumeau.py — r4_jumeau.py + option R5b ALTERNER (désactivée par défaut).
# r4_jumeau.py — référence flottante du moteur R4a (contrôle seulement, jamais dans le chemin d'apprentissage).
#   jumeau(U, ids, cibles, cfg, etat)  : même architecture en float64, sur les valeurs des poids utilisés.
#     etat = None     : jumeau libre (dérive du forward entier) ;
#     etat = état d'un forward entier stocké : jumeau aligné, chaque valeur intermédiaire remplacée par la valeur entière
#     (y + (y_entier − y).detach()), le gradient passant par la fonction dérivable : on mesure la seule rétropropagation.
#   Modele : même architecture en PyTorch ordinaire (bf16 / fp32), pour les comparaisons d'apprentissage (R4b).
import math
ALTERNER = False               # R5b : rôles des flux échangés dans les blocs impairs
COEF_G = None                  # R5c : coefficient par bloc sur la sortie de G (liste de flottants), ou None
ABLATION = set()               # R5c : branches mises à zéro à l'évaluation, ex. {("G", 2)}
SONDE = None                   # R5c : liste qui reçoit, par bloc, (sortie F, sortie G, flux reçu par F, flux reçu par G)
import torch
import r4_entier as R

def val(x, e=None):
    if e is None: return x.q.double() * 2.0 ** x.e
    return x.double() * 2.0 ** e

def jumeau(U, ids, cibles, cfg, etat=None):
    W = {n: val(u).requires_grad_() for n, u in U.items()}
    cale = (lambda y, ref: y) if etat is None else (lambda y, ref: y + (ref - y).detach())
    B, T = ids.shape; d, nh, hd = cfg["d"], cfg["nh"], cfg["hd"]
    ctx = R.contexte(B, T, ids.device); M = ctx["masque"]
    res = lambda r: val(r, R.E_RES)
    def rms(x, G, ref=None):
        h = G * x / torch.sqrt((x * x).mean(-1, keepdim=True))
        return h if ref is None else cale(h, val(ref))
    def F(j, x, Mm):
        A = Mm is not None
        h = rms(x, W[f"{j}.g1"], Mm["h"] if A else None)
        q, k, v = h @ W[f"{j}.q"], h @ W[f"{j}.k"], h @ W[f"{j}.v"]
        if A: q, k, v = cale(q, val(Mm["q"])), cale(k, val(Mm["k"])), cale(v, val(Mm["v"]))
        outs = []
        for hh in range(nh):
            sl = slice(hh * hd, (hh + 1) * hd)
            z = (q[:, sl] @ k[:, sl].t()) / math.sqrt(hd)
            p = torch.softmax(torch.where(M, z * math.log(2), torch.full_like(z, -1e300)), -1)
            if A: p = cale(p, val(Mm["p"][hh], -14))
            outs.append(p @ v[:, sl])
        a = torch.cat(outs, -1)
        if A: a = cale(a, val(Mm["a"]))
        return a @ W[f"{j}.o"]
    def Gf(j, x, Mm):
        A = Mm is not None
        h = rms(x, W[f"{j}.g2"], Mm["h"] if A else None)
        u = h @ W[f"{j}.up"]
        if A: u = cale(u, val(Mm["u"]))
        return torch.relu(u) @ W[f"{j}.down"]
    x0 = W["tok"][ids.reshape(-1)] + W["pos"][ctx["pos"]]
    if etat is not None: x0 = cale(x0, res(etat["x0"]))
    mode = "std" if etat is None and cfg.get("_mode") == "std" else (etat["mode"] if etat is not None else "rev")
    if mode == "rev":
        X1, X2 = x0, x0
        for j in range(cfg["L"]):
            Mf, Mg = etat["mem"][j] if etat is not None else (None, None)
            if Mf is not None: X2 = cale(X2, res(Mf["x"]))
            X1 = X1 + F(j, X2, Mf)
            if Mg is not None: X1 = cale(X1, res(Mg["x"]))
            X2 = X2 + Gf(j, X1, Mg)
        xf = (X1 + X2) / 2
    else:
        x = x0
        for j in range(cfg["L"]):
            Mf, Mg = etat["mem"][j] if etat is not None else (None, None)
            if Mf is not None: x = cale(x, res(Mf["x"]))
            x = x + F(j, x, Mf)
            if Mg is not None: x = cale(x, res(Mg["x"]))
            x = x + Gf(j, x, Mg)
        xf = x
    if etat is not None: xf = cale(xf, res(etat["xf"]))
    hf = rms(xf, W["gf"], etat["hf"] if etat is not None else None)
    Lg = hf @ W["head"]
    perte = torch.nn.functional.cross_entropy(Lg * math.log(2), cibles.reshape(-1)) / math.log(2)
    return perte, W, Lg

def comparer(grads, W):
    """cos et rapport des normes, par tenseur et global ; grads : FP entiers ; W : feuilles du jumeau après backward."""
    out = {}; A_, B_ = [], []
    for n, w in W.items():
        gi = R_val(grads[n]).flatten(); gf = w.grad.flatten()
        c = float(gi @ gf / (gi.norm() * gf.norm() + 1e-300)); r = float(gi.norm() / (gf.norm() + 1e-300))
        out[n] = (c, r); A_.append(gi); B_.append(gf)
    A_, B_ = torch.cat(A_), torch.cat(B_)
    out["*"] = (float(A_ @ B_ / (A_.norm() * B_.norm())), float(A_.norm() / B_.norm()))
    return out

def R_val(g):
    return g.m.double() * 2.0 ** g.e


class Modele(torch.nn.Module):
    """Même architecture, en flottant ordinaire (pour R4b) : plongements, pile réversible ou standard, RMSNorm, softmax
    en base 2, MLP ReLU, tête non liée, perte en bits. Initialisation : mêmes écarts types (uniforme)."""
    def __init__(self, cfg, mode="rev", graine=0):
        super().__init__()
        self.cfg, self.mode = cfg, mode
        g = torch.Generator().manual_seed(graine)
        V, d, L, dff, T = cfg["V"], cfg["d"], cfg["L"], cfg["dff"], cfg["Tmax"]
        def u(*forme, std): return torch.nn.Parameter((torch.rand(*forme, generator=g) * 2 - 1) * std * math.sqrt(3))
        self.tok, self.pos = u(V, d, std=1.0), u(T, d, std=0.25)
        self.W = torch.nn.ParameterDict()
        for i in range(L):
            for n in ("q", "k", "v"): self.W[f"{i}_{n}"] = u(d, d, std=d ** -0.5)
            self.W[f"{i}_o"] = u(d, d, std=(d * 2 * L) ** -0.5)
            self.W[f"{i}_up"] = u(d, dff, std=d ** -0.5); self.W[f"{i}_down"] = u(dff, d, std=(dff * 2 * L) ** -0.5)
            self.W[f"{i}_g1"] = torch.nn.Parameter(torch.ones(d)); self.W[f"{i}_g2"] = torch.nn.Parameter(torch.ones(d))
        self.gf = torch.nn.Parameter(torch.ones(d)); self.head = u(d, V, std=d ** -0.5)
    def forward(self, ids, cibles, par_jeton=False):
        cfg = self.cfg; B, T = ids.shape; nh, hd = cfg["nh"], cfg["hd"]; W = self.W
        def rms(x, G): return G * x * torch.rsqrt((x.float() * x.float()).mean(-1, keepdim=True) + 1e-12).to(x.dtype)
        def F_(j, x):
            h = rms(x, W[f"{j}_g1"])
            q, k, v = [(h @ W[f"{j}_{n}"]).view(B, T, nh, hd).transpose(1, 2) for n in ("q", "k", "v")]
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=math.log(2) / math.sqrt(hd))
            return a.transpose(1, 2).reshape(B, T, -1) @ W[f"{j}_o"]
        def F0(j, x): return F_(j, x) * (0 if ("F", j) in ABLATION else 1)
        def G(j, x):
            y = torch.relu(rms(x, W[f"{j}_g2"]) @ W[f"{j}_up"]) @ W[f"{j}_down"]
            if COEF_G: y = y * COEF_G[j]
            return y * (0 if ("G", j) in ABLATION else 1)
        x0 = self.tok[ids] + self.pos[:T][None]
        if self.mode == "rev":
            X1, X2 = x0, x0
            for j in range(cfg["L"]):
                if ALTERNER and j % 2:
                    f = F0(j, X1); X2 = X2 + f; g_ = G(j, X2); X1 = X1 + g_; rf, rg = X2, X1
                else:
                    f = F0(j, X2); X1 = X1 + f; g_ = G(j, X1); X2 = X2 + g_; rf, rg = X1, X2
                if SONDE is not None: SONDE.append((f.detach(), g_.detach(), rf.detach(), rg.detach()))
            x = (X1 + X2) / 2
        else:
            x = x0
            for j in range(cfg["L"]):
                f = F0(j, x); x = x + f; xf_ = x; g_ = G(j, x); x = x + g_
                if SONDE is not None: SONDE.append((f.detach(), g_.detach(), xf_.detach(), x.detach()))
        Lg = rms(x, self.gf) @ self.head
        Lf = Lg.float().reshape(-1, cfg["V"])
        if par_jeton:
            return torch.nn.functional.cross_entropy(Lf * math.log(2), cibles.reshape(-1), reduction="none") / math.log(2), Lf.argmax(-1)
        return torch.nn.functional.cross_entropy(Lf * math.log(2), cibles.reshape(-1)) / math.log(2)
