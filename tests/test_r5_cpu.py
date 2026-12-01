import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ast, torch
import r4_entier as R4, r5_entier as R5, r5_jumeau as J5

# Vérifications rapides du moteur R5 (options de la note v1.1, §5.10), petite configuration, CPU.
src = open("r5_entier.py", encoding="utf-8").read(); tree = ast.parse(src)
fl = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (float, complex))]
print("audit source r5_entier : flottants littéraux", fl)

cfg = R4.config(V=256, d=64, nh=4, L=4, dff=128, Tmax=32)
texte = ("Les hommes naissent et demeurent libres et égaux en droits. Les distinctions sociales ne peuvent être fondées "
         "que sur l'utilité commune. ").encode() * 3
D = torch.tensor(list(texte), dtype=torch.int64)

def courir(M, mode, n, plan=None):
    P = M.initialiser(cfg, graine=1); opt = M.Lion(P, pas_log2=-9); ech = M.Echelles(); pertes = []
    for s in range(n):
        if plan: M.COEF_G = plan(s)
        ids, cib = M.lot(D, 4, 32, 7, s, "cpu")
        with M.SansFloat():
            Lq, k, *_ = M.pas_apprentissage(P, opt, ids, cib, cfg, ech, mode)
        pertes.append(Lq)
    return M.empreinte(P), pertes, ech

# 1. options coupées : R5 = R4 au bit près
for mode in ("rev", "std"):
    e4, p4, _ = courir(R4, mode, 20); e5, p5, _ = courir(R5, mode, 20)
    print(f"options coupées, {mode} : empreintes identiques {e4 == e5}, pertes identiques {p4 == p5}")

# 2. LION_SYM : décroissance du moment vers 0 des deux côtés
m = torch.tensor([-5, -99, 5, 99]); R5.LION_SYM = False; a = R5._sh15(32440 * m); R5.LION_SYM = True; b = R5._sh15(32440 * m)
print("moment sans gradient, R4 :", a.tolist(), "; LION_SYM :", b.tolist(), "(R4 : −5 et −99 sont des points fixes)")

# 3. coefficient variable n/16 (échauffement, §5.10) + LION_SYM : reconstructions exactes, aucun flottant
plan = lambda s: [(1, 0), (1, 0)] + [((64, 56, 40, 16)[min(s // 3, 3)], 4)] * 2
R5.LION_SYM = True; e, p, ech = courir(R5, "rev", 12, plan)
print(f"échauffement + LION_SYM : reconstructions {ech.rec_ok} ✓ / {ech.rec_ko} ✗, écarts d'exposant {ech.ecarts}")
R5.COEF_G = [(1, 0)] * 2 + [(16, 4)] * 2; x = torch.randint(-10 ** 12, 10 ** 12, (1000,))
print("coefficient 16/16 = identité exacte :", bool((R5._coef(x, 2) == x).all()))
R5.COEF_G = None; R5.LION_SYM = False

# 4. ALTERNER : reconstruction exacte
R5.ALTERNER = True; e, p, ech = courir(R5, "rev", 10); R5.ALTERNER = False
print(f"ALTERNER : reconstructions {ech.rec_ok} ✓ / {ech.rec_ko} ✗")

# 5. jumeau BF16 : retrait d'une branche pendant l'entraînement = gradient exactement nul
J5.ABLATION = {("G", 2), ("G", 3)}
mdl = J5.Modele(cfg, "rev", 3); ids, cib = R4.lot(D, 4, 32, 3, 0, "cpu"); mdl(ids, cib).backward()
print("jumeau, MLP 2–3 retirés : gradient nul", all(float(p.grad.abs().sum()) == 0 for n, p in mdl.named_parameters() if n.endswith(("2_up", "3_up", "2_down", "3_down"))))
J5.ABLATION = set()
