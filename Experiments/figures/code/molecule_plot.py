"""Draw molecular structures on Matplotlib axes measured in millimetres."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from rdkit import Chem
from rdkit.Chem import rdDepictor

available_fonts = {font.name for font in font_manager.fontManager.ttflist}
FONT = next(
    (
        name
        for name in ("Arial", "Helvetica", "Liberation Sans")
        if name in available_fonts
    ),
    "DejaVu Sans",
)
plt.rcParams.update(
    {
        "font.family": FONT,
        "pdf.fonttype": 42,
        "mathtext.default": "regular",
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
    }
)

INK, MUTED, RULE = "#1d2733", "#68727f", "#c9cfd6"


def mix(color, t):
    """Blend toward white by share t."""
    c = np.array(mcolors.to_rgb(color))
    return tuple(c * (1 - t) + t)


class Canvas:
    """A matplotlib figure whose axes are in millimetres (origin lower left)."""

    def __init__(self, w, h, y0=0.0):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 25.4, (h - y0) / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(y0, h)
        self.ax.axis("off")

    def text(
        self,
        x,
        y,
        s,
        size=6.5,
        color=INK,
        ha="center",
        va="center",
        weight="normal",
        **kw,
    ):
        return self.ax.text(
            x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, **kw
        )

    def head(self, x, y, letter, title, size=7.4):
        self.text(x, y, letter, size=8.8, weight="bold", ha="left")
        self.text(x + 4.4, y, title, size=size, weight="bold", ha="left")

    def line(self, xs, ys, color=INK, lw=0.6, **kw):
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", **kw)

    def rule(self, y, x0=0, x1=None, color=RULE, lw=0.5):
        self.line([x0, self.w if x1 is None else x1], [y, y], color=color, lw=lw)

    def arrow(self, p, q, color=INK, lw=0.8, ms=7, rad=0.0, style="-|>", **kw):
        self.ax.add_patch(
            FancyArrowPatch(
                p,
                q,
                arrowstyle=style,
                mutation_scale=ms,
                lw=lw,
                color=color,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=0,
                shrinkB=0,
                zorder=5,
                **kw,
            )
        )

    def dot(self, x, y, color, r=1.2, fill=True, lw=0.7):
        self.ax.add_patch(
            Circle((x, y), r, fc=color if fill else "white", ec=color, lw=lw, zorder=4)
        )

    def box(self, x, y, w, h, fc="white", ec=RULE, lw=0.6, z=2):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def mol_coords(smiles, rotate=None, flip=False, seed=None):
    """Lay out a SMILES or RDKit molecule, preserving existing atom order."""
    mol = (
        Chem.Mol(smiles) if isinstance(smiles, Chem.Mol) else Chem.MolFromSmiles(smiles)
    )
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    xy = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y]
            for i in range(mol.GetNumAtoms())
        ]
    )
    xy = xy - xy.mean(axis=0)
    if rotate is None:
        if len(xy) > 1:
            w, v = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
            ang = np.arctan2(v[1, 1], v[0, 1])
            R0 = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
            xy = xy @ R0.T
        rotate = 0.0
    if flip:
        xy[:, 0] *= -1
    th = np.deg2rad(rotate)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return mol, xy @ R.T


def atom_text(atom, show_h=True):
    s = atom.GetSymbol()
    radical = "\u2022" if atom.GetNumRadicalElectrons() else ""
    if s == "C" and atom.GetFormalCharge() == 0:
        return radical
    h = atom.GetTotalNumHs() if show_h else 0
    t = s
    if h == 1:
        t += "H"
    elif h > 1:
        t += f"H$_{h}$"
    q = atom.GetFormalCharge()
    if q:
        t += (
            "$^{"
            + ("+" if q > 0 else "−")
            + ("" if abs(q) == 1 else str(abs(q)))
            + "}$"
        )
    return t + radical


# Atom colours of the PhD thesis chemical style (chapters/shared/style/tokens.tex), black carbon and hydrogen.
THESIS_ATOM_COLORS = {
    "N": "#3050F8",
    "O": "#FF0D0D",
    "F": "#237A23",
    "Cl": "#168A45",
    "Br": "#A62929",
    "I": "#940094",
    "S": "#C6C62C",
    "P": "#FF8000",
    "B": "#FFB5B5",
    "Si": "#F0C8A0",
    "Mg": "#50721C",
    "Se": "#7B4AB5",
}


def draw_mol(
    cv,
    smiles,
    center,
    bond=7.0,
    rotate=None,
    flip=False,
    halo=None,
    halo_r=None,
    fade=None,
    color=INK,
    lw=1.0,
    fontsize=6.6,
    label_all=False,
    atom_color=None,
    coords=None,
    mol=None,
    dash=None,
    show_idx=False,
    text_h=True,
    right=None,
    bond_hl=None,
    rotate_override=None,
    label_scale=1.0,
    halo_mix=0.72,
    thesis_colors=False,
    skip=None,
    hang=False,
    *,
    render=None,
):
    """Draw a molecule centred at `center` in millimetres.

    An optional renderer receives the prepared coordinates and atom labels.
    """
    if coords is None or mol is None:
        mol, xy = mol_coords(smiles, rotate, flip)
    else:
        xy = coords
    if right is not None and xy[right][0] < xy[:, 0].mean():
        xy = xy * np.array([-1.0, 1.0])
    pos = xy * (bond / 1.5) + np.array(center)
    fade = fade or set()
    halo = halo or {}
    dash = dash or set()
    ax = cv.ax
    labels = {a.GetIdx(): atom_text(a, text_h) for a in mol.GetAtoms()}
    r_lab = {
        i: (
            0
            if not t
            else label_scale
            * (
                2.1
                + 1.0
                * (len(t.replace("$", "").replace("_", "").replace("^", "")) - 1)
                * 0.45
            )
        )
        for i, t in labels.items()
    }
    anchor = {}
    if (
        hang
    ):  # terminal OH, NH2 and the like: the element letter sits on the atom and H points away from the bond
        for a in mol.GetAtoms():
            i, t = a.GetIdx(), labels[a.GetIdx()]
            h = a.GetTotalNumHs()
            if (
                not t
                or a.GetDegree() != 1
                or not h
                or a.GetFormalCharge()
                or len(a.GetSymbol()) != 1
            ):
                continue
            nb = a.GetNeighbors()[0].GetIdx()
            if pos[nb][0] - pos[i][0] > 0.3 * bond:  # bond arrives from the right
                labels[i] = ("H" if h == 1 else f"H$_{h}$") + a.GetSymbol()
                anchor[i] = "right"
            else:
                anchor[i] = "left"
            r_lab[i] = label_scale * 2.8
    rings = mol.GetRingInfo().AtomRings()
    if render is not None:
        return render(
            cv,
            mol,
            xy,
            center,
            bond,
            halo,
            halo_r,
            halo_mix,
            bond_hl,
            labels,
            r_lab,
            fade,
            color,
            lw,
            fontsize,
            atom_color,
            thesis_colors,
            THESIS_ATOM_COLORS,
            dash,
            rings,
            anchor,
        )
    for i, c in halo.items():
        rr = halo_r if halo_r else bond * 0.46
        ax.add_patch(
            Circle(
                pos[i], rr, fc=mix(c, halo_mix) if halo_mix else c, ec="none", zorder=1
            )
        )
    for bi, c in (bond_hl or {}).items():
        b0 = mol.GetBondWithIdx(bi)
        p, q = pos[b0.GetBeginAtomIdx()], pos[b0.GetEndAtomIdx()]
        ax.plot(
            [p[0], q[0]],
            [p[1], q[1]],
            color=mix(c, 0.6),
            lw=bond * 1.1,
            solid_capstyle="round",
            zorder=1,
        )
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    for b in kek.GetBonds():
        if skip and b.GetIdx() in skip:  # drawn by the caller, for example as a wedge
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p, q = pos[i], pos[j]
        v = q - p
        L = np.hypot(*v)
        u = v / L
        n = np.array([-u[1], u[0]])
        a0 = p + u * r_lab[i]
        a1 = q - u * r_lab[j]
        faded = (i in fade) or (j in fade)
        col = "#aab2bb" if faded else color
        ls = (0, (2.0, 1.4)) if b.GetIdx() in dash else "-"
        order = b.GetBondTypeAsDouble()

        def seg(s, e, shift=0.0, l=lw):
            ax.plot(
                [s[0] + n[0] * shift, e[0] + n[0] * shift],
                [s[1] + n[1] * shift, e[1] + n[1] * shift],
                color=col,
                lw=l,
                solid_capstyle="round",
                ls=ls,
                zorder=2,
            )

        if order == 2:
            ring = next((r for r in rings if i in r and j in r), None)
            if ring is not None:
                c = pos[list(ring)].mean(axis=0)
                side = 1 if np.dot(c - (p + q) / 2, n) > 0 else -1
                seg(a0, a1)
                sh = side * bond * 0.16
                inner0, inner1 = a0 + u * bond * 0.14, a1 - u * bond * 0.14
                seg(inner0, inner1, sh)
            else:
                sh = bond * 0.085
                seg(a0, a1, sh)
                seg(a0, a1, -sh)
        elif order == 3:
            seg(a0, a1)
            seg(a0, a1, bond * 0.11)
            seg(a0, a1, -bond * 0.11)
        else:
            seg(a0, a1)
    for i, t in labels.items():
        if t:
            base = color if i not in fade else "#aab2bb"
            if thesis_colors and i not in fade:
                base = THESIS_ATOM_COLORS.get(mol.GetAtomWithIdx(i).GetSymbol(), color)
            ac = (atom_color or {}).get(i, base)
            ax.text(
                pos[i][0],
                pos[i][1] - 0.1,
                t,
                fontsize=fontsize,
                color=ac,
                ha="center",
                va="center",
                zorder=3,
                bbox=dict(fc="none", ec="none", pad=0),
            )
        if show_idx:
            ax.text(pos[i][0] + 1.4, pos[i][1] + 1.4, str(i), fontsize=4, color=MUTED)
    return pos


class MMAxes(Canvas):
    """Draw molecules (millimetre units) on an existing, already positioned matplotlib axes."""

    def __init__(self, ax):
        fig = ax.figure
        box = ax.get_position()
        self.ax, self.fig = ax, fig
        self.w = box.width * fig.get_figwidth() * 25.4
        self.h = box.height * fig.get_figheight() * 25.4
        ax.set_xlim(0, self.w)
        ax.set_ylim(0, self.h)
        ax.set_aspect("auto")
        ax.set_axis_off()
