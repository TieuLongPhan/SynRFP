"""SI Fig. S4: the three tokenizers on one real molecule (writes figures/si/si_tokenizers.pdf)."""
import random
from common import *
from rdkit.Chem import rdmolops

SMI = "CC(=O)Nc1ccccc1"                      # acetanilide
mol, XY = mol_coords(SMI, rotate=0)
N = mol.GetNumAtoms()
CLASS_COL = [BLUE, ORANGE, PURPLE, GOLD, "#2a9d8f", PINK, "#8d99ae", MAGENTA, NAVY]


def atom_label(a):
    return (a.GetSymbol(), a.GetIsAromatic(), a.GetFormalCharge(), a.GetTotalNumHs(), a.GetDegree())


def wl(mol, radius):
    """Return a list (per level) of {atom: class id}, with class ids stable when a class does not split."""
    levels = []
    cur = {a.GetIdx(): atom_label(a) for a in mol.GetAtoms()}
    ids = {}
    cls = {}
    for i, lab in cur.items():
        cls[i] = ids.setdefault(lab, len(ids))
    colors = {c: CLASS_COL[c % len(CLASS_COL)] for c in set(cls.values())}
    levels.append((dict(cls), dict(colors)))
    nxt_color = len(colors)
    for k in range(radius):
        sig = {}
        for a in mol.GetAtoms():
            nb = sorted((cls[n.GetIdx()], str(mol.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).GetBondType()))
                        for n in a.GetNeighbors())
            sig[a.GetIdx()] = (cls[a.GetIdx()], tuple(nb))
        ids2, new_cls, new_col, seen_parent = {}, {}, {}, set()
        for i in range(mol.GetNumAtoms()):
            s_ = sig[i]
            if s_ not in ids2:
                ids2[s_] = len(ids2)
                parent = s_[0]
                if parent not in seen_parent:
                    new_col[ids2[s_]] = colors[parent]; seen_parent.add(parent)
                else:
                    new_col[ids2[s_]] = CLASS_COL[nxt_color % len(CLASS_COL)]; nxt_color += 1
            new_cls[i] = ids2[s_]
        cls, colors = new_cls, new_col
        levels.append((dict(cls), dict(colors)))
    return levels


W, H = 176.0, 104.0
cv = Canvas(W, H, y0=-47.0)
WHITE_ON = lambda idx: {i: "white" for i in idx}
HET = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() != "C"]
# ------------------------------------------------------------------ a: WL
cv.head(0.5, 97.0, "a", "Weisfeiler–Lehman")
levels = wl(mol, 2)
prev_colors = set()
for k, (cls, colors) in enumerate(levels):
    cx = 24 + 56 * k
    halo = {i: colors[cls[i]] for i in range(N)}
    pos = draw_mol(cv, SMI, (cx, 85.0), bond=8.4, rotate=0, halo=halo, halo_r=2.7, halo_mix=0, fontsize=6.6,
                   atom_color=WHITE_ON(HET))
    now = {colors[cls[i]] for i in range(N)}
    if k:                                   # ring the atoms that took a new color in this round
        for i in range(N):
            if colors[cls[i]] not in prev_colors:
                cv.ax.add_patch(Circle(pos[i], 3.3, fc="none", ec=INK, lw=.9, zorder=5))
    prev_colors = now
    cv.text(cx, 72.0, "k = %d" % k, size=6.6, weight="bold")
    swatch = sorted(now)
    for j, col in enumerate(sorted(now)):
        cv.dot(cx + (j - (len(swatch) - 1) / 2) * 4.2, 67.0, col, r=1.5)
    if k < 2:
        cv.arrow((cx + 24, 85), (cx + 32, 85), lw=.8, ms=7)
        cv.text(cx + 28, 89.0, "refine", size=5.8, color=MUTED)
cv.rule(62.0)

# ------------------------------------------------------------------ b: Morgan
cv.head(0.5, 58.0, "b", "Morgan environments")
root = 3                                           # the amide nitrogen
dist = rdmolops.GetDistanceMatrix(mol)[root]
shade = {0: "#5402a4", 1: "#8f5fc7", 2: "#c4a9e3"}
for r in range(3):
    cx = 21 + 33 * r
    env = {i for i in range(N) if dist[i] <= r}
    halo = {i: shade[int(dist[i])] for i in env}
    pos = draw_mol(cv, SMI, (cx, 45.0), bond=6.6, rotate=0, halo=halo, halo_r=2.2, halo_mix=0,
                   fade=set(range(N)) - env, fontsize=5.4, lw=.85, atom_color={i: "white" for i in env if i in HET})
    ball = max(np.hypot(*(pos[i] - pos[root])) for i in env) + 3.4
    cv.ax.add_patch(Circle(pos[root], ball, fc="none", ec=shade[0], lw=.8, ls=(0, (3, 2)), zorder=5))
    cv.text(cx, 27.0, f"r = {r}", size=6.8, weight="bold")
# ------------------------------------------------------------------ c: paths
cv.head(98.0, 58.0, "c", "Paths")
path = [2, 1, 3, 4]                                # O=C-N-c
bonds = [mol.GetBondBetweenAtoms(a, b).GetIdx() for a, b in zip(path[:-1], path[1:])]


def seq(p):
    out = ""
    for j, a in enumerate(p):
        at = mol.GetAtomWithIdx(a)
        out += ("c" if at.GetIsAromatic() else at.GetSymbol())
        if j < len(p) - 1:
            bt = mol.GetBondBetweenAtoms(a, p[j + 1]).GetBondTypeAsDouble()
            out += {1.0: "–", 1.5: ":", 2.0: "=", 3.0: "≡"}[bt]
    return out


ramp = ["#f4b6bd", "#ea8791", "#db5b68", "#a8323f"]          # light to dark along the reading direction
for cx, order, name in ((116.0, path, "forward"), (154.0, path[::-1], "backward")):
    halo = {i: ramp[n] for n, i in enumerate(order)}
    draw_mol(cv, SMI, (cx, 45.0), bond=6.2, rotate=0, halo=halo, halo_r=2.3, halo_mix=0,
             fade=set(range(N)) - set(path), fontsize=5.4, lw=.85, atom_color=WHITE_ON(path))
    kept = seq(order) == min(seq(path), seq(path[::-1]))
    cv.text(cx, 30.0, seq(order), size=7.2, family="monospace", weight="bold" if kept else "normal",
            color="#a8323f" if kept else MUTED)
cv.text(135.0, 45.0, "=", size=10, color=MUTED)
cv.rule(24.0, 0, 176)

# ------------------------------------------------------------------ d: invariance
cv.head(0.5, 19.0, "d", "Redrawing or reordering atoms changes nothing")
perm = list(range(N)); random.Random(7).shuffle(perm)
mol_b = Chem.RenumberAtoms(mol, perm)
xy_b = np.zeros_like(XY)
for new, old in enumerate(perm):
    xy_b[new] = XY[old]
th = np.deg2rad(150.0)
Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
xy_b = (xy_b @ Rm.T) * np.array([-1.0, 1.0])
cls_a = wl(mol, 0)[0][0]
col_a = wl(mol, 0)[0][1]
lab_map = {atom_label(a): col_a[cls_a[a.GetIdx()]] for a in mol.GetAtoms()}
counts = {}
for a in mol.GetAtoms():
    counts[atom_label(a)] = counts.get(atom_label(a), 0) + 1
cb = {}
for a in mol_b.GetAtoms():
    cb[atom_label(a)] = cb.get(atom_label(a), 0) + 1
assert counts == cb
halo_a = {i: lab_map[atom_label(mol.GetAtomWithIdx(i))] for i in range(N)}
halo_b = {i: lab_map[atom_label(mol_b.GetAtomWithIdx(i))] for i in range(N)}
draw_mol(cv, SMI, (40, 8.0), bond=9.2, rotate=0, halo=halo_a, halo_r=2.3, halo_mix=0, fontsize=5.8, lw=.9,
         atom_color=WHITE_ON(HET))
draw_mol(cv, None, (136, 8.0), bond=9.2, coords=xy_b, mol=mol_b, halo=halo_b, halo_r=2.3, halo_mix=0,
         fontsize=5.8, lw=.9, atom_color=WHITE_ON([i for i, a in enumerate(mol_b.GetAtoms()) if a.GetSymbol() != "C"]))
cv.text(88, 8.0, "=", size=11, color=MUTED)
tally = [lab_map[lab] for lab, c in sorted(counts.items(), key=lambda t: -t[1]) for _ in range(c)]
for x in (40, 136):
    for j, col in enumerate(tally):
        cv.dot(x + (j - (len(tally) - 1) / 2) * 4.4, -6.0, col, r=1.3)

# ------------------------------------------------------------------ e: different graphs, equal counts
cv.rule(-12.5, 0, 176)
cv.head(0.5, -16.0, "e", "Different graphs can give equal counts")
PAIR = (("C1CCC2CCCCC2C1", "decalin"), ("C1CCC(C1)C1CCCC1", "bicyclopentyl"))
mols = [Chem.MolFromSmiles(s_) for s_, _ in PAIR]
union = Chem.CombineMols(*mols)                    # one WL run, so colors are shared between the two
cls_u, col_u = wl(union, 2)[2]
n0 = mols[0].GetNumAtoms()
rows = []
for j, ((smi, name), cx, rot) in enumerate(zip(PAIR, (40, 136), (0, None))):
    idx = range(j * n0, j * n0 + mols[j].GetNumAtoms())
    halo = {i - j * n0: col_u[cls_u[i]] for i in idx}
    draw_mol(cv, smi, (cx, -26.0), bond=7.4, rotate=rot, halo=halo, halo_r=2.2, halo_mix=0, fontsize=5.8, lw=.9)
    cv.text(cx, -37.0, name, size=6.4, style="italic")
    rows.append(sorted(col_u[cls_u[i]] for i in idx))
assert rows[0] == rows[1]
cv.text(88, -26.0, "≠", size=11, color=MUTED)
for x in (40, 136):
    for j, col in enumerate(rows[0]):
        cv.dot(x + (j - (len(rows[0]) - 1) / 2) * 4.4, -43.0, col, r=1.3)
cv.text(88, -43.0, "=", size=11, color=MUTED)
cv.save('si/si_tokenizers.pdf')
