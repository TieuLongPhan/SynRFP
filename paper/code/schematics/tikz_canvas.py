"""TikZ output for the structure figures.

`TikzCanvas` has the same millimetre drawing interface as `common.Canvas` (text, line, rule,
arrow, dot, box, and an `ax` with add_patch/plot/text), so the figure scripts can switch from
matplotlib to TikZ by changing only the canvas. Molecules are drawn by `draw_mol_tikz` with the
bond, atom and colour conventions of the PhD thesis chemical style (shared/style/rxnstyle.tex).
`save` writes a .tex fragment that the supplement loads with \\structfig, so the structures use
LaTeX fonts and exact line widths and no intermediate PDF is rendered. The loading document needs
tikz (arrows.meta, backgrounds), amsmath and amssymb.
"""
import re
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
from rdkit import Chem

PT_PER_MM = 72.27 / 25.4
UNICODE = {"−": "$-$", "–": "--", "—": "---", "★": "$\\star$", "→": "$\\rightarrow$",
           "⁻": "$^{-}$", "⁺": "$^{+}$", "²": "$^{2}$", "³": "$^{3}$", "✓": "\\checkmark{}",
           "✗": "$\\times$", "·": "$\\cdot$", "‡": "$^{\\ddagger}$", "Δ": "$\\mathsf{\\Delta}$",
           "ρ": "$\\rho$", "±": "$\\pm$", "…": "\\ldots{}", "≤": "$\\leq$", "≥": "$\\geq$",
           "←": "$\\leftarrow$", "≠": "$\\neq$", "•": "\\textsuperscript{\\textbullet}"}


def _escape(text):
    """Escape LaTeX specials outside $...$ and translate the unicode symbols used in the figures."""
    out = []
    for k, part in enumerate(re.split(r"(\$[^$]*\$)", str(text))):
        if k % 2:
            part = part.replace("\u2212", "-").replace("\u2013", "-").replace("\u00b7", "\\cdot ")
            # digits and upright letters in scripts take the sans text font of the labels
            part = part.replace("\\Delta", "\\mathsf{\\Delta}")
            out.append(re.sub(r"([_^])(?:\{(\d+)\}|(\d)|\\mathrm\{([A-Z])\})",
                              lambda m: m[1] + "{\\textsf{" + (m[2] or m[3] or m[4]) + "}}", part))
            continue
        part = (part.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
                .replace("#", "\\#").replace("_", "\\_").replace("{", "\\{").replace("}", "\\}"))
        for u, t in UNICODE.items():
            part = part.replace(u, t)
        out.append(part)
    s = "".join(out)
    return s.replace("$$", "")


class _Ax:
    """The subset of the matplotlib axes interface the figure scripts call on `cv.ax`."""

    def __init__(self, cv):
        self.cv = cv

    def add_patch(self, patch, *args, **kw):
        fc = patch.get_facecolor()
        ec = patch.get_edgecolor()
        lw = patch.get_linewidth()
        fill = None if (fc is None or fc[3] == 0 or not patch.get_fill()) else fc
        edge = None if (ec is None or ec[3] == 0 or lw == 0) else ec
        layer = "back" if (patch.get_zorder() or 1) < 2 else "main"
        name = type(patch).__name__
        if name == "Circle":
            self.cv.circle(*patch.center, patch.radius, fill=fill, edge=edge, lw=lw, layer=layer)
        elif name == "Ellipse":
            self.cv.ellipse(*patch.center, patch.width / 2, patch.height / 2, fill=fill, edge=edge, lw=lw, layer=layer)
        elif name == "Rectangle":
            x, y = patch.get_xy()
            self.cv.rect(x, y, patch.get_width(), patch.get_height(), fill=fill, edge=edge, lw=lw, layer=layer)
        else:
            raise NotImplementedError(name)
        return patch

    def plot(self, xs, ys, *args, color="black", lw=.6, ls="-", solid_capstyle="round", zorder=2, **kw):
        if args and isinstance(args[0], str) and args[0] in ("o", "D", "s"):
            for x, y in zip(np.ravel(xs), np.ravel(ys)):
                self.cv.circle(x, y, kw.get("ms", 3) / PT_PER_MM / 2, fill=mcolors.to_rgba(color))
            return
        self.cv.line(list(np.ravel(xs)), list(np.ravel(ys)), color=color, lw=lw, ls=ls,
                     layer="back" if zorder < 2 else "main")

    def text(self, x, y, s, fontsize=6.5, color="black", ha="center", va="center", **kw):
        self.cv.text(x, y, s, size=fontsize, color=color, ha=ha, va=va, weight=kw.get("fontweight", "normal"))

    def scatter(self, xs, ys, s=10, c=None, color=None, marker="o", **kw):
        col = color if color is not None else (c if c is not None else "black")
        for x, y in zip(np.ravel(xs), np.ravel(ys)):
            self.cv.circle(x, y, np.sqrt(s) / PT_PER_MM / 2, fill=mcolors.to_rgba(col))


class TikzCanvas:
    """A TikZ picture whose coordinates are millimetres with the origin at the lower left."""

    is_tikz = True

    def __init__(self, w, h, y0=0.0):
        self.w, self.h, self.y0 = w, h, y0
        self.colors = {}
        self.back, self.main = [], []
        self.ax = _Ax(self)
        self.fig = None

    # colours ---------------------------------------------------------------------------
    def _c(self, color):
        r, g, b, _ = mcolors.to_rgba(color)
        key = "%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))
        if key not in self.colors:
            self.colors[key] = f"c{len(self.colors)}"
        return self.colors[key]

    @staticmethod
    def _p(x, y):
        return f"({x:.3f}mm,{y:.3f}mm)"

    def _emit(self, layer, s):
        (self.back if layer == "back" else self.main).append(s)

    # primitives ------------------------------------------------------------------------
    def text(self, x, y, s, size=6.5, color="#1d2733", ha="center", va="center", weight="normal", **kw):
        horiz = {"left": "west", "right": "east", "center": ""}[ha]
        vert = {"bottom": "south", "baseline": "base", "top": "north", "center": "", "center_baseline": ""}[va]
        anchor = (f"{vert} {horiz}".strip() or "center") if vert != "base" else (
            "base" + (f" {horiz}" if horiz else ""))
        font = f"\\fontsize{{{size:.2f}}}{{{size * 1.2:.2f}}}\\selectfont"
        if weight == "bold":
            font += "\\bfseries"
        if kw.get("style") == "italic":
            font += "\\itshape"
        if kw.get("family") == "monospace":
            font += "\\ttfamily"
        body = _escape(s)
        opts = [f"anchor={anchor}", "inner sep=0pt", f"text={self._c(color)}", f"font={font}"]
        if "\n" in str(s):
            body = body.replace("\n", "\\\\")
            opts.append(f"align={ {'left': 'left', 'right': 'right', 'center': 'center'}[ha] }")
        if kw.get("rotation"):
            opts.append(f"rotate={kw['rotation']}")
        self._emit("main", f"\\node[{','.join(opts)}] at {self._p(x, y)} {{{body}}};")

    def head(self, x, y, letter, title, size=7.4):
        self.text(x, y, letter, size=8.8, weight="bold", ha="left")
        self.text(x + 4.4, y, title, size=size, weight="bold", ha="left")

    def line(self, xs, ys, color="#1d2733", lw=.6, ls="-", layer="main", **kw):
        pts = " -- ".join(self._p(x, y) for x, y in zip(xs, ys))
        dash = ""
        if ls not in ("-", "solid", None):
            on, off = (ls[1] if isinstance(ls, tuple) else (2.0, 1.4))[:2]
            dash = f",dash pattern=on {on * lw:.2f}pt off {off * lw:.2f}pt"
        self._emit(layer, f"\\draw[draw={self._c(color)},line width={lw:.2f}pt,line cap=round,line join=round{dash}] {pts};")

    def rule(self, y, x0=0, x1=None, color="#c9cfd6", lw=.5):
        self.line([x0, self.w if x1 is None else x1], [y, y], color=color, lw=lw)

    def arrow(self, p, q, color="#1d2733", lw=.8, ms=7, rad=0.0, style="-|>", **kw):
        tip = "{Latex[length=%.2fmm,width=%.2fmm]}" % (ms * .32, ms * .24)
        spec = {"-|>": f"-{tip}", "<|-|>": f"{tip}-{tip}", "<|-": f"{tip}-"}.get(style, f"-{tip}")
        self._emit("main", f"\\draw[{spec},draw={self._c(color)},fill={self._c(color)},line width={lw:.2f}pt] "
                           f"{self._p(*p)} -- {self._p(*q)};")

    def circle(self, x, y, r, fill=None, edge=None, lw=.5, layer="main"):
        opts = [f"fill={self._c(fill)}" if fill is not None else "fill=none"]
        if fill is not None and len(fill) == 4 and fill[3] < 1:
            opts.append(f"fill opacity={fill[3]:.2f}")
        opts.append(f"draw={self._c(edge)},line width={lw:.2f}pt" if edge is not None else "draw=none")
        self._emit(layer, f"\\path[{','.join(opts)}] {self._p(x, y)} circle[radius={r:.3f}mm];")

    def ellipse(self, x, y, rx, ry, fill=None, edge=None, lw=.5, layer="main"):
        opts = [f"fill={self._c(fill)}" if fill is not None else "fill=none"]
        opts.append(f"draw={self._c(edge)},line width={lw:.2f}pt" if edge is not None else "draw=none")
        self._emit(layer, f"\\path[{','.join(opts)}] {self._p(x, y)} ellipse[x radius={rx:.3f}mm,y radius={ry:.3f}mm];")

    def rect(self, x, y, w, h, fill=None, edge=None, lw=.5, layer="main"):
        opts = [f"fill={self._c(fill)}" if fill is not None else "fill=none"]
        opts.append(f"draw={self._c(edge)},line width={lw:.2f}pt" if edge is not None else "draw=none")
        self._emit(layer, f"\\path[{','.join(opts)}] {self._p(x, y)} rectangle {self._p(x + w, y + h)};")

    def polygon(self, pts, fill="#1d2733", layer="main"):
        path = " -- ".join(self._p(x, y) for x, y in pts)
        self._emit(layer, f"\\fill[fill={self._c(fill)}] {path} -- cycle;")

    def dot(self, x, y, color, r=1.2, fill=True, lw=.7):
        self.circle(x, y, r, fill=mcolors.to_rgba(color) if fill else mcolors.to_rgba("white"),
                    edge=mcolors.to_rgba(color), lw=lw)

    def box(self, x, y, w, h, fc="white", ec="#c9cfd6", lw=.6, z=2):
        self.rect(x, y, w, h, fill=mcolors.to_rgba(fc) if fc not in (None, "none") else None,
                  edge=mcolors.to_rgba(ec) if ec not in (None, "none") else None, lw=lw)

    # output ----------------------------------------------------------------------------
    def source(self):
        colors = "\n".join(f"\\definecolor{{{n}}}{{HTML}}{{{k}}}%" for k, n in self.colors.items())
        body = "\n".join(["\\begin{pgfonlayer}{background}", *self.back, "\\end{pgfonlayer}", *self.main])
        return f"""\\begingroup%
\\renewcommand{{\\sfdefault}}{{phv}}%
\\renewcommand{{\\familydefault}}{{\\sfdefault}}%
\\def\\baselinestretch{{1}}%
\\normalfont%
\\pgfsetlayers{{background,main}}%
{colors}
\\begin{{tikzpicture}}[x=1mm,y=1mm]
\\useasboundingbox (0,{self.y0:.3f}) rectangle ({self.w:.3f},{self.h:.3f});
{body}
\\end{{tikzpicture}}%
\\endgroup%
"""

    def save(self, path):
        tex = Path(path).with_suffix(".tex")
        tex.write_text(self.source())
        print("wrote", tex)


def _mix(color, t):
    c = np.array(mcolors.to_rgb(color))
    return tuple(c * (1 - t) + t) + (1.0,)


def draw_mol_tikz(cv, mol, xy, center, bond, halo, halo_r, halo_mix, bond_hl, labels, r_lab, fade, color,
                  lw, fontsize, atom_color, thesis_colors, atom_colors, dash, rings, anchor=None):
    """Emit one molecule. Geometry (shortened bonds, double-bond offsets) follows common.draw_mol."""
    pos = xy * (bond / 1.5) + np.array(center)
    for i, c in (halo or {}).items():
        rr = halo_r if halo_r else bond * .46
        cv.circle(*pos[i], rr, fill=_mix(c, halo_mix) if halo_mix else mcolors.to_rgba(c), layer="back")
    for bi, c in (bond_hl or {}).items():
        b0 = mol.GetBondWithIdx(bi)
        p, q = pos[b0.GetBeginAtomIdx()], pos[b0.GetEndAtomIdx()]
        cv.line([p[0], q[0]], [p[1], q[1]], color=_mix(c, .6), lw=bond * 1.1, layer="back")
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    for b in kek.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p, q = pos[i], pos[j]
        v = q - p
        u = v / np.hypot(*v)
        n = np.array([-u[1], u[0]])
        a0, a1 = p + u * r_lab[i], q - u * r_lab[j]
        col = "#aab2bb" if (i in fade or j in fade) else color
        ls = (0, (2.0, 1.4)) if b.GetIdx() in dash else "-"

        def seg(s, e, shift=0.0):
            cv.line([s[0] + n[0] * shift, e[0] + n[0] * shift], [s[1] + n[1] * shift, e[1] + n[1] * shift],
                    color=col, lw=lw, ls=ls)
        order = b.GetBondTypeAsDouble()
        bdir = mol.GetBondWithIdx(b.GetIdx()).GetBondDir()
        if order == 1 and bdir in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH):
            w = bond * .11                               # half width at the wide end; narrow end at atom i
            s0 = p + u * r_lab[i]
            if bdir == Chem.BondDir.BEGINWEDGE:
                cv.polygon([s0, a1 + n * w, a1 - n * w], fill=col)
            else:
                for t in np.linspace(.2, 1, 5):
                    m = s0 + (a1 - s0) * t
                    cv.line([m[0] - n[0] * w * t, m[0] + n[0] * w * t], [m[1] - n[1] * w * t, m[1] + n[1] * w * t],
                            color=col, lw=lw * .55)
            continue
        if order == 2:
            ring = next((r for r in rings if i in r and j in r), None)
            if ring is not None:
                c = pos[list(ring)].mean(axis=0)
                side = 1 if np.dot(c - (p + q) / 2, n) > 0 else -1
                seg(a0, a1)
                seg(a0 + u * bond * .14, a1 - u * bond * .14, side * bond * .16)
            else:
                seg(a0, a1, bond * .085)
                seg(a0, a1, -bond * .085)
        elif order == 3:
            seg(a0, a1); seg(a0, a1, bond * .11); seg(a0, a1, -bond * .11)
        else:
            seg(a0, a1)
    for i, t in labels.items():
        if not t:
            continue
        base = color if i not in fade else "#aab2bb"
        if thesis_colors and i not in fade:
            base = atom_colors.get(mol.GetAtomWithIdx(i).GetSymbol(), color)
        ha = (anchor or {}).get(i, "center")
        half = fontsize * .135                                       # half the width of one capital letter, mm
        x = pos[i][0] + {"left": -half, "right": half, "center": 0.0}[ha]
        cv.text(x, pos[i][1], t, size=fontsize, color=(atom_color or {}).get(i, base), ha=ha)
    return pos
