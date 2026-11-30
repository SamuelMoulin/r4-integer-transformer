import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ast, time, torch, math
import r4_entier as R, r4_jumeau as J

# 0. audit du source : aucun flottant littéral, aucun appel à math / float
src = open("r4_entier.py", encoding="utf-8").read(); tree = ast.parse(src)
fl = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (float, complex))]
nm = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in ("float", "math", "double")]
at = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in ("float", "double", "half", "bfloat16", "float32", "float64", "float16")]
print("audit source :", fl, nm, at)

# constantes
import math as m_
print("TAB[0..3]", R.TAB[:4].tolist(), "attendu", [round(65536 * 2 ** (-i / 256)) for i in range(4)],
      "max écart", max(abs(int(R.TAB[i]) - round(65536 * 2 ** (-i / 256))) for i in range(R.TAB.numel() - 1)))
print("LN2", R.LN2, round(m_.log(2) * 2 ** 30))
x = torch.tensor([1, 2, 3, 65536, 100000, 1 << 40], dtype=torch.int64)
print("ilog2", (R.ilog2_q16(x).double() / 65536).tolist(), [m_.log2(int(v)) for v in x])

torch.manual_seed(0)
cfg = R.config(V=256, d=64, nh=4, L=2, dff=256, Tmax=32)
texte = ("Les hommes naissent et demeurent libres et égaux en droits. Les distinctions sociales ne peuvent être fondées "
         "que sur l'utilité commune. ").encode() * 3
D = torch.tensor(list(texte), dtype=torch.int64)

# 1. initialisation : zéro float, déterminisme
with R.SansFloat() as sf:
    P = R.initialiser(cfg, graine=1)
print("init : zéro float", sf.n_ops, "ops ; empreinte", R.empreinte(P), R.empreinte(R.initialiser(cfg, 1)), R.empreinte(R.initialiser(cfg, 2)))
for n in ("tok", "0.q", "0.o", "head"):
    v = P[n].double() * 2.0 ** -30; print(f"  {n:6s} std {float(v.std()):.4f}")

for mode in ("rev", "std"):
    print("=== mode", mode)
    P = R.initialiser(cfg, graine=1)
    ech = R.Echelles(); ech.nouveau_pas(); U = R.utilises(P, ech)
    ids, cib = R.lot(D, 4, 32, 7, 0, "cpu")
    with R.SansFloat() as sf:
        Lg, eL, et = R.avant(U, ids, cfg, ech, mode, stocker=True)
        gL, Lq, n = R.perte(Lg, eL, cib)
        gs = R.arriere(U, et, gL, cfg, ech, reconstruire=False)
    print("fwd+bwd stocké zéro float :", sf.n_ops, "ops ; perte", Lq / 65536 / n, "bits/octet (≈ 8 attendu)")
    if mode == "rev":
        X1r, X2r = R.inverser(U, et["X1"], et["X2"], cfg, et["ctx"], R.Echelles())
        print("reconstruction x0 bit-exacte :", torch.equal(X1r, et["x0"]) and torch.equal(X2r, et["x0"]))
        Lg2, eL2, et2 = R.avant(U, ids, cfg, ech, mode, stocker=False)
        gL2, _, _ = R.perte(Lg2, eL2, cib)
        with R.SansFloat() as sf:
            gr = R.arriere(U, et2, gL2, cfg, ech, reconstruire=True)
        eq = all(torch.equal(gs[k].m, gr[k].m) and gs[k].e == gr[k].e for k in gs)
        print("gradients reconstruits = stockés :", eq, "| exposants vérifiés", ech.verifies, "écarts", ech.ecarts, "| zéro float", sf.n_ops)
    perte_f, W, _ = J.jumeau(U, ids, cib, cfg, et); perte_f.backward()
    c = J.comparer(gs, W)
    print(f"jumeau aligné : perte {float(perte_f):.4f} ; global cos {c['*'][0]:.5f} r {c['*'][1]:.4f}")
    pire = sorted(((v[0], k, v[1]) for k, v in c.items() if k != "*"))[:5]
    print("  pires :", [(k, round(cc, 4), round(rr, 3)) for cc, k, rr in pire])
    perte_l, Wl, Lgl = J.jumeau(U, ids, cib, dict(cfg, _mode=mode), None)
    print(f"  jumeau libre perte {float(perte_l):.5f} vs entier {Lq / 65536 / n:.5f}, écart logits rel "
          f"{float((Lgl - J.val(Lg, eL)).norm() / Lgl.norm()):.2e}")

# 3. mini surapprentissage
for mode in ("rev", "std"):
    P = R.initialiser(cfg, graine=1); opt = R.Lion(P, pas_log2=-9); ech = R.Echelles(); t0 = time.time()
    for s in range(150):
        ids, cib = R.lot(D, 4, 32, 7, s, "cpu")
        Lq, n, *_ = R.pas_apprentissage(P, opt, ids, cib, cfg, ech, mode)
        if s % 30 == 0 or s == 149: print(mode, s, round(Lq / 65536 / n, 3))
    print(mode, f"{time.time() - t0:.1f}s ; recadrages", len(opt.journal), "écrêtages", ech.ecretages, "nuls", ech.nuls,
          "écarts", ech.ecarts, "/", ech.verifies, "bits max", ech.bits_max)
    print("  changements d'exposant (5 plus fréquents)", sorted(ech.changements.items(), key=lambda kv: -kv[1])[:5])
    print("  génération :", R.generer(P, texte[:24], 40, cfg, mode))
