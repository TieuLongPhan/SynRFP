"""Reaction drawing helpers shared by the structure figures: centre marking, class names and TikZ reaction rows."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
from style import schwaller_style as style  # noqa: E402
from common import draw_mol, mol_coords  # noqa: E402
from tikz_canvas import TikzCanvas  # noqa: E402

ROOT = HERE.parents[1]
NAMES = {"ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3", "tpl_b": "TPL B",
         "schneider_b": "Schneider B", "mech_1": "Mech L1", "mech_2": "Mech L2", "syntemp_r1": "SynTemp R1",
         "syntemp_r2": "SynTemp R2", "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB"}


def flat(rxn):
    out = []
    for side in rxn.split(">>"):
        parts = []
        for smi in side.split("."):
            m = Chem.MolFromSmiles(smi)
            if m is None:
                parts.append(smi)
                continue
            Chem.RemoveStereochemistry(m)
            parts.append(Chem.MolToSmiles(m))
        out.append(".".join(sorted(parts)))
    return ">>".join(out)


RED, TEAL = "#D1332E", "#009E73"      # thesis colours for broken and formed bonds


def sup(formula):
    out, i = "", 0
    while i < len(formula):
        out += f"$_{{{formula[i]}}}$" if formula[i].isdigit() else formula[i]
        i += 1
    return out


# Condensed structural formulas for small species, keyed by canonical SMILES.
CONDENSED = {"CO": "CH3OH", "CCO": "C2H5OH", "O": "H2O", "N": "NH3", "Cl": "HCl", "Br": "HBr",
             "I": "HI", "F": "HF", "O=C=O": "CO2", "O=O": "O2", "[H][H]": "H2", "CC#N": "CH3CN",
             "CC(C)=O": "(CH3)2CO", "C=O": "HCHO", "OO": "H2O2", "C[O-]": "CH3O⁻",
             "[OH-]": "OH⁻", "[Na+]": "Na⁺", "[K+]": "K⁺", "[Cl-]": "Cl⁻",
             "[Br-]": "Br⁻", "[I-]": "I⁻", "[H+]": "H⁺"}

CONDENSED.update({"[O]O": "HO2\u2022", "[O]OCO": "HOCH2OO\u2022", "OO": "H2O2", "[OH]": "HO\u2022", "O=S(=O)(O)O": "H2SO4", "CC(=O)O": "CH3COOH", "O=C(O)C(F)(F)F": "CF3COOH",
                  "ClCCl": "CH2Cl2", "ClC(Cl)Cl": "CHCl3", "CS(C)=O": "DMSO", "CN(C)C=O": "DMF",
                  "C1CCOC1": "THF", "CCN(CC)CC": "Et3N"})


def small_label(m):
    smi = Chem.MolToSmiles(m)
    return sup(CONDENSED.get(smi, rdMolDescriptors.CalcMolFormula(m)))


def centre(left, right):
    """Atoms outside the maximum common substructure of the two largest species."""
    ml = max((Chem.MolFromSmiles(x) for x in left), key=lambda m: m.GetNumHeavyAtoms() if m else -1)
    mr = max((Chem.MolFromSmiles(x) for x in right), key=lambda m: m.GetNumHeavyAtoms() if m else -1)
    if ml is None or mr is None:
        return {}, {}
    res = rdFMCS.FindMCS([ml, mr], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=False,
                         atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny)
    q = Chem.MolFromSmarts(res.smartsString) if res.numAtoms else None
    keep_l = set(ml.GetSubstructMatch(q)) if q is not None else set()
    keep_r = set(mr.GetSubstructMatch(q)) if q is not None else set()
    out_l = {i: RED for i in range(ml.GetNumAtoms()) if i not in keep_l}
    out_r = {i: TEAL for i in range(mr.GetNumAtoms()) if i not in keep_r}
    if len(out_l) > .6 * ml.GetNumAtoms() or len(out_r) > .6 * mr.GetNumAtoms():
        return {}, {}
    return (ml, out_l), (mr, out_r)


def signature(mol, i):
    """Radius-1 environment of an atom: element, charge and the sorted (bond order, neighbour element) pairs."""
    a = mol.GetAtomWithIdx(i)
    nb = sorted((str(b.GetBondType()), b.GetOtherAtom(a).GetSymbol()) for b in a.GetBonds())
    return (a.GetSymbol(), a.GetFormalCharge(), a.GetIsAromatic(), a.GetTotalNumHs(), tuple(nb))


RC_C = "#db5b68"     # reaction centre, as in Fig. S1 and Fig. 1e


def _bond_env(m, i):
    a = m.GetAtomWithIdx(i)
    nbrs = sorted((n.GetSymbol(), str(m.GetBondBetweenAtoms(i, n.GetIdx()).GetBondType())) for n in a.GetNeighbors())
    return a.GetTotalNumHs(), a.GetFormalCharge(), tuple(nbrs)


def centre_atoms(species_left, species_right):
    """Reaction centre per species from a maximum common substructure between each reactant and the
    best-matching product (and vice versa). Atoms outside the match, or matched atoms whose hydrogen
    count, charge or degree changes, belong to the centre. Returns {(side, k): set(atom idx)} or None."""
    L = [Chem.MolFromSmiles(x) for x in species_left]
    R = [Chem.MolFromSmiles(x) for x in species_right]
    if any(m is None for m in L + R):
        return None
    out = {}
    for side, mols, others in (("l", L, R), ("r", R, L)):
        for k, m in enumerate(mols):
            if m.GetNumHeavyAtoms() <= 3:
                out[(side, k)] = set()
                continue
            best = None
            for o in others:
                if o.GetNumHeavyAtoms() <= 1:
                    continue
                res = rdFMCS.FindMCS([m, o], timeout=2, atomCompare=rdFMCS.AtomCompare.CompareElements,
                                     bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                                     ringMatchesRingOnly=True)
                if res.numAtoms and (best is None or res.numAtoms > best[0].numAtoms):
                    best = (res, o)
            if best is None:
                out[(side, k)] = set(range(m.GetNumAtoms()))
                continue
            q = Chem.MolFromSmarts(best[0].smartsString)
            mi, oi = m.GetSubstructMatch(q), best[1].GetSubstructMatch(q)
            pair = dict(zip(mi, oi))
            rc = {i for i in range(m.GetNumAtoms()) if i not in pair}
            rc |= {i for i, j in pair.items() if _bond_env(m, i) != _bond_env(best[1], j)}
            # unmatched heavy atoms count only when they are attached to the matched core
            out[(side, k)] = {i for i in rc if i not in pair and any(n.GetIdx() in pair for n in
                              m.GetAtomWithIdx(i).GetNeighbors())} | {i for i in rc if i in pair}
    return out


def marks(species_left, species_right):
    """Per species: {atom: colour}. Red = environment lost by the reaction (negative signed count), green = gained."""
    mols = {("l", k): Chem.MolFromSmiles(x) for k, x in enumerate(species_left)}
    mols.update({("r", k): Chem.MolFromSmiles(x) for k, x in enumerate(species_right)})
    net = {}
    for (side, k), m in mols.items():
        if m is None:
            continue
        for i in range(m.GetNumAtoms()):
            net[signature(m, i)] = net.get(signature(m, i), 0) + (1 if side == "r" else -1)
    # Candidates per signature on the side where its count is in surplus. When more atoms carry a
    # signature than its net count, keep only that many, choosing those closest to the atoms whose
    # signature changed without ambiguity, so equivalent spectator groups are not highlighted.
    cand = {}
    for (side, k), m in mols.items():
        if m is None:
            continue
        for i in range(m.GetNumAtoms()):
            n = net[signature(m, i)]
            if (side == "l" and n < 0) or (side == "r" and n > 0):
                cand.setdefault(signature(m, i), []).append((side, k, i))
    anchors = {}
    for sg, atoms in cand.items():
        if len(atoms) <= abs(net[sg]):
            for side, k, i in atoms:
                anchors.setdefault((side, k), set()).add(i)
    chosen = set()
    for sg, atoms in cand.items():
        if len(atoms) <= abs(net[sg]):
            chosen.update(atoms)
            continue

        def dist(a):
            side, k, i = a
            anc = anchors.get((side, k), set())
            if not anc:
                return 0.0
            dm = Chem.GetDistanceMatrix(mols[(side, k)])
            return min(dm[i][j] for j in anc)
        chosen.update(sorted(atoms, key=dist)[:abs(net[sg])])
    out = {}
    for (side, k), m in mols.items():
        if m is None:
            out[(side, k)] = {}
            continue
        changed = {i: (RED if side == "l" else TEAL) for (sd, kk, i) in chosen if (sd, kk) == (side, k)}
        if len(changed) > .5 * m.GetNumAtoms():
            changed = {}
        out[(side, k)] = (changed, changed)
    return out, mols


# Class names where the dataset defines them. Schneider: index -> reaction code (Schneider et al. 2015
# ordering, checked against the SynProp copy of the dataset) and name for the codes shown. USPTO50K:
# index -> superclass. Mech L2 labels are already names. TPL and SynTemp classes are template clusters.
SCHNEIDER_CODES = ['1.2.1', '1.2.4', '1.2.5', '1.3.6', '1.3.7', '1.3.8', '1.6.2', '1.6.4', '1.6.8', '1.7.4',
                   '1.7.6', '1.7.7', '1.7.9', '1.8.5', '10.1.1', '10.1.2', '10.1.5', '10.2.1', '10.4.2', '2.1.1',
                   '2.1.2', '2.1.7', '2.2.3', '2.3.1', '2.6.1', '2.6.3', '2.7.2', '3.1.1', '3.1.5', '3.1.6',
                   '3.3.1', '3.4.1', '5.1.1', '6.1.1', '6.1.3', '6.1.5', '6.2.1', '6.2.2', '6.2.3', '6.3.1',
                   '6.3.7', '7.1.1', '7.2.1', '7.3.1', '7.9.2', '8.1.4', '8.1.5', '8.2.1', '9.1.6', '9.3.1']
SCHNEIDER_NAMES = {'1.7.6': 'methyl esterification', '2.6.3': 'Fischer\u2013Speier esterification'}
USPTO_SUPER = ['alkylation/arylation', 'acylation', 'C\u2013C bond formation',
               'heterocycle formation', 'protection', 'deprotection', 'reduction', 'oxidation',
               'FG interconversion', 'FG addition']


_ecmap = pd.read_csv(ROOT / "data/ecreact_labels/ecreact_label_map.csv", dtype=str)
EC_MAP = {(int(r.level), int(r.index)): r.ec for r in _ecmap.itertuples()}   # SynRFP request 78C
EC_NAMES = {"1": "oxidoreductase", "2": "transferase", "3": "hydrolase", "4": "lyase", "5": "isomerase",
            "6": "ligase", "7": "translocase",
            "3.1": "hydrolases acting on ester bonds",
            "3.5": "hydrolases acting on carbon-nitrogen bonds, other than peptide bonds"}


EC2_NAMES = {"1.1": "acting on the CH-OH group of donors", "2.2": "transferring aldehyde or ketonic groups",
             "2.6": "transferring nitrogenous groups", "3.2": "glycosylases",
             "3.4": "acting on peptide bonds (peptidases)",
             "3.5": "acting on carbon-nitrogen bonds, other than peptide bonds",
             "4.1": "carbon-carbon lyases", "4.3": "carbon-nitrogen lyases",
             "5.1": "racemases and epimerases", "5.2": "cis-trans-isomerases",
             "5.3": "intramolecular oxidoreductases"}


def ec_of(endpoint, label):
    level = int(str(endpoint)[-1]) if str(endpoint)[-1].isdigit() else 3
    return EC_MAP.get((level, int(label)))


def class_code(endpoint, label):
    """Short label for a table cell."""
    if str(endpoint).startswith("ecreact"):
        ec = ec_of(endpoint, label)
        return ec if ec else str(label)
    if str(endpoint).startswith("schneider"):
        return SCHNEIDER_CODES[int(label)]
    if str(endpoint).startswith("uspto50k"):
        return str(int(label) + 1)
    return str(label).replace("_", " ")


def class_name(endpoint, label):
    """Full class name, or None when the dataset gives no name."""
    if str(endpoint).startswith("ecreact"):
        ec = ec_of(endpoint, label)
        return f"EC {ec} {EC_NAMES[ec]}" if ec in EC_NAMES else None
    if str(endpoint).startswith("schneider"):
        code = SCHNEIDER_CODES[int(label)]
        return f"{code} {SCHNEIDER_NAMES[code]}" if code in SCHNEIDER_NAMES else code
    if str(endpoint).startswith("uspto50k"):
        return USPTO_SUPER[int(label)]
    if str(endpoint).startswith("mech_2"):
        return str(label).replace("_", " ")
    return None


def draw_rxn(cv, rxn, x0, x1, y, bond=5.0, partner=None, *, subtle_highlights=False, halo_k=.36, over=(),
             drop=(), above=None, below=None, fs=5.6, extra=None,
             arrow=17.0, pad=5.0, wrap=0.0, hang=False, plain=False, wedge=None):
    """Draw a reaction in one row. With `wrap` > 0 the products go `wrap` mm lower, below a downward arrow."""
    left, right = (side.split(".") for side in rxn.split(">>"))
    mk, mols = marks(left, right)
    if partner is not None:
        centre = centre_atoms(left, right)
        for (side, k), (halo, changed) in list(mk.items()):
            rc = centre.get((side, k), set()) if centre else set(changed)
            col = {i: RC_C for i in rc}
            mk[(side, k)] = (col, col)
    items = []
    for k, x in enumerate(left):
        if x in over:                              # written above the arrow instead
            continue
        if items:
            items.append((None, "p"))
        items.append((x, ("l", k)))
    items.append((None, "a"))
    first = True
    for k, x in enumerate(right):
        if x in drop:                              # by-product written below the arrow instead
            continue
        if not first:
            items.append((None, "p"))
        first = False
        items.append((x, ("r", k)))
    width = []
    for smi, key in items:
        m = Chem.MolFromSmiles(smi) if smi else None
        n = m.GetNumHeavyAtoms() if m else 0
        if key == "a":
            width.append(arrow if above or below else (8.0 if over else 6.0))
        elif key == "p":
            width.append(4.6)
        elif m is not None and Chem.MolToSmiles(m) in CONDENSED:
            width.append(7.0 + 2.2 * len(CONDENSED[Chem.MolToSmiles(m)]))
        elif n > 3:
            try:
                xy = mol_coords(smi)[1]
                width.append(np.ptp(xy[:, 0]) / 1.5 * bond + pad)
            except Exception:
                width.append(n ** .5 * bond * 1.35 + 4.0)
        else:
            width.append(7.5 + 2.0 * n)
    cut = next(i for i, (_, key) in enumerate(items) if key == "a") if wrap else 0
    rows = (width[:cut], width[cut + 1:]) if wrap else (width,)
    longest = max(sum(r) for r in rows)
    scale = min(1.0, (x1 - x0 - 2) / longest)
    draw_rxn.scale, draw_rxn.width = scale, longest
    x = x0 + ((x1 - x0) - sum(rows[0]) * scale) / 2
    for i, ((smi, key), w) in enumerate(zip(items, width)):
        if wrap and i == cut:                      # downward arrow, then the products centred underneath
            xm = (x0 + x1) / 2
            cv.arrow((xm, y - 6.5), (xm, y - wrap + 6.5), color=style.MUTED, lw=.6, ms=5)
            if below:
                cv.text(xm + 2.0, y - wrap / 2, below, size=6.2, color=style.MUTED, ha="left")
            x, y = x0 + ((x1 - x0) - sum(rows[1]) * scale) / 2, y - wrap
            continue
        w *= scale
        xc = x + w / 2
        x += w
        if key == "a":
            half = arrow / 2 - 1.3 if above or below else (3.4 if over else 2.6)
            cv.arrow((xc - half, y), (xc + half, y), color=style.MUTED, lw=.6, ms=5)
            if above:
                cv.text(xc, y + 2.4, above, size=6.2, color=style.TEXT)
            if below:
                cv.text(xc, y - 2.8, below, size=6.2, color=style.MUTED)
            if over and not above:
                cv.text(xc, y + 2.2, ", ".join(small_label(Chem.MolFromSmiles(o)) for o in over), size=5.8,
                        color=style.TEXT)
            continue
        if key == "p":
            cv.text(xc, y, "+", size=7, color=style.MUTED)
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None or "*" in smi:
            cv.text(xc, y, smi[:12], size=4.4, color=style.MUTED)
            continue
        if m.GetNumHeavyAtoms() <= 3 or Chem.MolToSmiles(m) in CONDENSED:
            cv.text(xc, y, small_label(m), size=6.4, color=style.TEXT)
            continue
        entry = mk[key] if mk[key] else ({}, {})
        halo, changed = ({}, {}) if plain else (entry[0], entry[1])
        if extra and key in extra:                 # further atoms to mark; reaction-centre colours win
            halo = {**extra[key], **halo}
        bhl = {b.GetIdx(): changed_color for b in m.GetBonds()
               for changed_color in [changed.get(b.GetBeginAtomIdx()) or changed.get(b.GetEndAtomIdx())]
               if changed_color}
        b_eff = bond * min(1, scale + .03)
        if wedge and key in wedge:                 # solid or hashed bond at this stereocenter only
            at = wedge[key]
            flat_mol = Chem.Mol(m)
            Chem.RemoveStereochemistry(flat_mol)
            xy = mol_coords(flat_mol)[1]
            st = Chem.Mol(m)
            for a in st.GetAtoms():
                if a.GetIdx() != at:
                    a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            conf = Chem.Conformer(st.GetNumAtoms())
            for k, (px, py) in enumerate(xy):
                conf.SetAtomPosition(k, (float(px), float(py), 0.0))
            st.RemoveAllConformers()
            st.AddConformer(conf)
            Chem.WedgeMolBonds(st, st.GetConformer())
            drawn = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondDir()) for b in st.GetBonds()
                     if b.GetBondDir() in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH)]
            assert len(drawn) == 1 and drawn[0][0] == at, drawn
            draw_rxn.wedges.append(drawn[0])
            draw_mol(cv, smi, (xc, y), bond=b_eff, lw=.8, fontsize=fs, label_scale=.48, coords=xy, mol=st,
                     thesis_colors=True, halo={at: RC_C}, halo_r=b_eff * halo_k, halo_mix=.45, hang=hang)
            continue
        try:
            if partner is not None:
                draw_mol(cv, smi, (xc, y), bond=b_eff, lw=.8, fontsize=fs, label_scale=.48,
                         thesis_colors=True, halo=halo, halo_r=b_eff * halo_k, halo_mix=.45, hang=hang)
            else:
                draw_mol(cv, smi, (xc, y), bond=b_eff, lw=.8, fontsize=fs, label_scale=.48,
                         thesis_colors=True, halo=halo, halo_r=b_eff * .38, halo_mix=.6, bond_hl=bhl)
        except Exception:
            cv.text(xc, y, smi[:12], size=4.4, color=style.MUTED)


def badges(cv, x, y, items):
    """Coloured dot and plain label, as in the count-token panels of Fig. 1."""
    for text, color in items:
        cv.ax.add_patch(plt.Circle((x + 1.3, y), 1.15, fc=color, ec="none", zorder=3))
        cv.text(x + 3.2, y, text, size=6.0, color=style.TEXT, ha="left", zorder=4)
        x += 3.2 + 1.9 * len(text) * .62 + 2.8


def pred_badges(r, good_first=True):
    ok, bad = "#2fa37a", "#e0525e"
    d_ok = str(r.pred_D) == str(r.true_label)
    du_ok = str(r.pred_DU) == str(r.true_label)
    e = r.endpoint
    lab = lambda v: class_name(e, v) if e.startswith(("uspto50k", "mech_2")) else class_code(e, v)
    if d_ok and not du_ok:
        return [(f"true and D: {lab(r.true_label)}", ok), (f"D+U: {lab(r.pred_DU)}", bad)]
    return [(f"true: {lab(r.true_label)}", "#9aa3ad"), (f"D: {lab(r.pred_D)}", ok if d_ok else bad),
            (f"D+U: {lab(r.pred_DU)}", ok if du_ok else bad)]


def pick(frame, endpoints, per=1):
    rows = []
    for e in endpoints:
        sub = frame[frame.endpoint == e]
        if "collision_rxn" in sub and sub.collision_rxn.notna().any():
            sub = sub[sub.rxn.map(flat) != sub.collision_rxn.map(flat)]
        sub = sub[sub.n_heavy_atoms <= 30].sort_values(["n_D_wrong_DU_right", "n_heavy_atoms"],
                                                      ascending=[False, True]) if "n_D_wrong_DU_right" in sub else sub
        rows.append(sub.head(per))
    return pd.concat(rows)


def foot(cv, x, y, row):
    """Line under a reaction: plain text columns where the row gives `columns`, marked badges otherwise."""
    if isinstance(row.get("columns"), list):
        for dx, text, bold in row["columns"]:
            cv.text(x + dx, y, text, size=6.2, weight="bold" if bold else "normal", ha="left", color=style.TEXT)
        return
    badges(cv, x, y, row["badges"])


def title(cv, x, y, row):
    """Cell heading, preceded by a bold panel letter where the row gives `letter`."""
    if isinstance(row.get("letter"), str):
        cv.text(x, y, row["letter"], size=8.6, weight="bold", ha="left")
        x += 3.8
    cv.text(x, y, NAMES.get(row.endpoint, row.endpoint), size=6.0, weight="bold", ha="left", color=style.TEXT)


def figure(rows, path, title_left, title_right, letters, second_col, pair=False):
    """One reaction per cell. With `pair`, the first half of `rows` fills the left
    column and the second half the right column."""
    style.apply_style(7)
    rows = [r for _, r in rows.iterrows()]
    if pair:
        n = (len(rows) + 1) // 2
        cells = [(rows[i], rows[i + n] if i + n < len(rows) else None) for i in range(n)]
    else:
        cells = [(r, None) for r in rows]
    W, rowh = 176.0, 25.0
    single = not pair and all(second_col(r) is None for r in rows)
    head = 8.0 if title_left else 1.0
    H = head + len(cells) * rowh
    cv = TikzCanvas(W, H)
    if title_left:
        cv.text(2, H - 3.5, title_left, size=7, weight="bold", ha="left")
        cv.text(90, H - 3.5, title_right, size=7, weight="bold", ha="left")

    for i, (r, r2) in enumerate(cells):
        y = H - head - (i + .5) * rowh + 2
        if i:
            cv.line([2, 174], [y + 12.2, y + 12.2], color="#d9dde2", lw=.6)
        title(cv, 2.5, y + 9.4, r)
        draw_rxn(cv, r.rxn, 2, 174 if single else 86, y, bond=r.get("bond", 5.0), plain=bool(r.get("plain", False)))
        foot(cv, 2.5, y - 9.8, r)
        if r2 is not None:
            title(cv, 90.5, y + 9.4, r2)
            draw_rxn(cv, r2.rxn, 90, 174, y, bond=r2.get("bond", 5.0), plain=bool(r2.get("plain", False)))
            foot(cv, 90.5, y - 9.8, r2)
        elif not pair and second_col(r) is not None:
            rxn2, text2 = second_col(r)
            draw_rxn(cv, rxn2, 90, 174, y)
            badges(cv, 90, y - 9.8, [(text2, "#6b7280")])
    if pair:
        cv.line([88, 88], [1, H - head + 1], color="#d9dde2", lw=.6)
    cv.save(path)
