"""Encode mapped transition WL fingerprints on the frozen barrier cohorts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import os
from pathlib import Path
import struct
import sys
from time import monotonic

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "78_clustering_barrier_ceiling"))
import barrier78 as B
from common78 import BASE, D, DU, Pins, digest, export, read, write
from synrfp.graph.molecule import Molecule

REQUEST = "baa63eefb837c78bdcd305a347a2c940310640f8"
COUNT_ARMS = ("D", "DU", "ITS", "ITS_center")
NEW_ARMS = ("ITS", "ITS_center", "D_ITS")
ARM_WIDTH = 256
TARGETS = B.TARGETS
FLAGS = {
    "mapped_parse_failure": 1, "unmapped_atoms": 2, "duplicate_map_numbers": 4,
    "unequal_map_sets": 8, "element_mismatch": 16, "mapped_graph_refusal": 32,
}
PAIR = struct.Struct("<Qi")
STATE = {}


def require(valid, description):
    if not valid:
        raise ValueError(description)


def signed_bytes(counter):
    return b"".join(PAIR.pack(int(token), int(count)) for token, count in sorted(counter.items()))


def source_reactions(pins, values):
    original = {}
    properties = pins.plan(Path(values["b97xd3"][0]["native_root"]))
    barrier_root = Path(values["gdb7"][0]["native_root"])
    seal = read(pins.use(barrier_root / "plan_seal.json"))
    barrier = read(pins.use(barrier_root / "plan.json", seal["plan_sha256"]))
    map_path = BASE / "synrxn_dmpnn_reference_v1/mapping/snar/mapping_READY.json"
    for name in TARGETS:
        src, y = values[name]
        if name in ("gdb7", "cyclo"):
            plan = barrier
            root = plan["tables"][name]
            path = root["raw_path"]
            target = root["source_target_column"]
            reaction = "rxn_smiles"
        else:
            plan = properties
            path = plan["tables"][name]["raw_path"]
            target = src["target"]
            reaction = "rxn" if name == "snar" else "aam"
        path = pins.use(path, plan["pinned_files"][path])
        table = pd.read_csv(path, dtype={"r_id": str})
        require(len(table) == len(y) and np.allclose(table[target], y, rtol=0, atol=1e-11),
                f"Mapped source targets differ from benchmark: {name}")
        frozen = pd.read_csv(src["table"], dtype={"r_id": str})
        require(np.array_equal(frozen.row_id, np.arange(len(y))), f"Changed row positions: {name}")
        if "r_id" in table:
            require(table.r_id.is_unique and np.array_equal(table.r_id, frozen.r_id),
                    f"Source identifiers differ: {name}")
        records = table[reaction].to_numpy(dtype=str)
        provenance = "author_atom_map"
        if name == "snar":
            rec = read(pins.use(map_path))
            require(rec["phase"] == "complete" and rec["source_csv_sha256"] == digest(path) and
                    rec["mapped_rows"] == len(table) and rec["confidence_filter_applied"] is False,
                    "Archived SNAr mapping receipt mismatch")
            maps = pd.read_csv(pins.use(rec["mapped_csv"], rec["mapped_csv_sha256"]), dtype={"r_id": str})
            require(np.array_equal(maps.r_id, table.r_id) and
                    np.array_equal(maps.source_position, np.arange(len(table))) and
                    np.array_equal(maps.source_reaction, records),
                    "Archived SNAr mapping rows differ")
            records = maps.mapped_reaction.to_numpy(dtype=str)
            provenance = "archived_study40_RXNMapper_v2"
        original[name] = (records, provenance)
    return original


def parsed_side(side, remove_h):
    parts = []
    for text in side.split("."):
        params = Chem.SmilesParserParams()
        params.removeHs = remove_h
        params.parseName = False
        params.allowCXSMILES = False
        value = Chem.MolFromSmiles(text, params)
        if value is None or not value.GetNumAtoms():
            raise ValueError("mapped side parser refused a component")
        parts.append(value)
    return parts


def side_text(molecules, strip_map):
    parts = []
    for source in molecules:
        result = Chem.Mol(source) if strip_map else source
        if strip_map:
            for atom in result.GetAtoms():
                atom.SetAtomMapNum(0)
        parts.append(Chem.MolToSmiles(result, canonical=True, isomericSmiles=True))
    return ".".join(sorted(parts))


def atom_map(molecules):
    maps = {}
    missing = duplicated = hydrogen = 0
    for molecule in molecules:
        for atom in molecule.GetAtoms():
            number = atom.GetAtomMapNum()
            hydrogen += atom.GetAtomicNum() == 1
            if number <= 0:
                missing += 1
            else:
                duplicated += number in maps
                maps[number] = atom.GetAtomicNum()
    return maps, missing, duplicated, hydrogen


def problems(before, after):
    l, r = before[0], after[0]
    flags = 0
    if before[1] or after[1]:
        flags |= FLAGS["unmapped_atoms"]
    if before[2] or after[2]:
        flags |= FLAGS["duplicate_map_numbers"]
    if l.keys() != r.keys():
        flags |= FLAGS["unequal_map_sets"]
    if any(l[k] != r[k] for k in l.keys() & r.keys()):
        flags |= FLAGS["element_mismatch"]
    return flags


def paired_node_graph(before, after, labels):
    sides = []
    for graph in (before, after):
        maps = {i: attrs.get("atom_map") for i, attrs in graph.nodes(data=True)}
        require(len(set(maps.values())) == len(maps) and all(isinstance(x, int) and x > 0 for x in maps.values()),
                "Missing or duplicated map numbers after graph parsing")
        nodes = {maps[i]: tuple(attrs[key] for key in labels) for i, attrs in graph.nodes(data=True)}
        edges = {tuple(sorted((maps[i], maps[j]))): attrs["order"]
                 for i, j, attrs in graph.edges(data=True)}
        sides.append((nodes, edges))
    (ln, le), (rn, re) = sides
    require(ln.keys() == rn.keys(), "Different mapping rosters after graph parsing")
    changed = set()
    nodes = {}
    for k, prev in ln.items():
        next_ = rn[k]
        if prev != next_:
            changed.add(k)
        nodes[k] = {attr: (left, right) for attr, left, right in zip(labels, prev, next_)}
    edges = {}
    for u, v in le.keys() | re.keys():
        prev, next_ = le.get((u, v), 0), re.get((u, v), 0)
        if prev != next_:
            changed.update((u, v))
        edges[u, v] = {"order": (prev, next_)}
    return Molecule.from_dicts(nodes, edges), changed


def its_tokens(graph, changed, tokenizer):
    local = set(changed)
    frontier = set(changed)
    for _ in range(2):
        frontier = {u for v in frontier for u in graph.adj.get(v, ())} - local
        local.update(frontier)
    provenance = tokenizer.tokens_with_provenance(graph, 2)
    full = Counter({token: len(emitters) for token, emitters in provenance.items()})
    center = Counter({token: n for token, roots in provenance.items()
                      if (n := sum(root in local for root, _ in roots))})
    return full, center


def mapped_tokens(record, expected, repaired):
    if not record or record.lower() == "nan":
        return FLAGS["mapped_parse_failure"], FLAGS["mapped_parse_failure"], False, False, None, FLAGS["mapped_parse_failure"]
    try:
        if record.count(">>") == 1:
            sides = record.split(">>")
        else:
            rr, agents, pp = record.split(">")
            sides = (".".join(x for x in (rr, agents) if x), pp)
        raw_parts = [parsed_side(side, False) for side in sides]
        normalized = [parsed_side(side, True) for side in sides]
    except ValueError:
        return FLAGS["mapped_parse_failure"], FLAGS["mapped_parse_failure"], False, False, None, FLAGS["mapped_parse_failure"]
    audit = [atom_map(parts) for parts in normalized]
    raw = [atom_map(parts) for parts in raw_parts]
    raw_flags = problems(*raw)
    normalized_flags = problems(*audit)
    raw_h = any(row[3] for row in raw)
    normalized_h = any(row[3] for row in audit)
    plain = tuple(side_text(parts, True) for parts in normalized)
    require(plain == expected, "Mapped record does not reproduce frozen molecular sides")
    if raw_flags:
        return raw_flags, raw_flags, raw_h, normalized_h, None, normalized_flags
    # Keep source-explicit atoms in the joint graph. Folding a mapped hydrogen
    # on just one side can remove a valid correspondence for a proton transfer.
    mapped = [side_text(parts, False) for parts in raw_parts]
    native = B.STATE["native"]
    bh = B.STATE["bh"]
    try:
        if repaired:
            from synkit.IO import smiles_to_graph
            graphs = [smiles_to_graph(side, drop_non_aam=False, sanitize=True,
                      use_index_as_atom_map=False, include_stereo_descriptors=False) for side in mapped]
        else:
            graphs = [bh._graph(side) for side in mapped]
        require(all(g is not None for g in graphs), "Refused mapped graph")
        graph, changed = paired_node_graph(*graphs, native.NODE_ATTRS)
    except (ValueError, AttributeError, TypeError, KeyError):
        return raw_flags, FLAGS["mapped_graph_refusal"], raw_h, normalized_h, None, normalized_flags
    full, center = its_tokens(graph, changed, B.STATE["tokenizer"])
    return raw_flags, 0, raw_h, normalized_h, (full, center, bool(changed)), normalized_flags


def batch(job):
    name, start, stop = job
    frame, anchors, original_ok = B.STATE["frames"][name]
    native = B.STATE["native"]
    records = STATE["records"][name][0]
    results = []
    for i in range(start, stop):
        left, right = frame.left.iat[i], frame.right.iat[i]
        repaired = not original_ok[i]
        a, b = B.side_tokens(left, repaired), B.side_tokens(right, repaired)
        delta, union, _ = native.token_algebra(a, b)
        d2048 = native._packed(a, b, "parity", 2048, "delta")
        d1024 = native._packed(a, b, "parity", 1024, "delta")
        du = np.concatenate((d1024, native._packed(a, b, "parity", 1024, "union")))
        exact = [signed_bytes(delta), signed_bytes(union)]
        try:
            raw, flags, raw_h, h, mapped, normalized_flags = mapped_tokens(records[i], (left, right), repaired)
        except Exception as exc:
            raise ValueError(f"{name} row {i}: {exc}") from exc
        features = np.zeros((3, ARM_WIDTH), dtype=np.uint8)
        if mapped is not None:
            full, center, changed = mapped
            def packed(counts, bits):
                return native._packed(Counter(), counts, "parity", bits, "union")
            features[0] = packed(full, 2048)
            if changed:
                features[1] = packed(center, 2048)
            features[2] = np.concatenate((d1024, packed(full, 1024)))
            exact.extend((signed_bytes(full), signed_bytes(center)))
        else:
            changed = False
            exact.extend((None, None))
        results.append((exact, features, raw, flags, raw_h, h, changed, normalized_flags,
                        (not np.array_equal(d2048, anchors[0][i]), not np.array_equal(du, anchors[1][i])),
                        d2048, du))
    return start, results


def exact_stats(ids, target):
    roster, groups = np.unique(ids, return_inverse=True)
    n = np.bincount(groups)
    means = np.bincount(groups, weights=target) / n
    residual = target - means[groups]
    between = target - target.mean()
    return dict(classes=len(roster), repeated_rows=int(n[n > 1].sum()), repeated_share=float(n[n > 1].sum() / len(target)),
                within_sse=float(residual @ residual), total_sse=float(between @ between))


def summarize_counts(name, keys, y, usable):
    count = []
    for scope, eligible in (("full", np.ones(len(y), dtype=bool)), ("complete_map", usable)):
        if not eligible.any():
            continue
        reference = exact_stats(keys[eligible, 0], y[eligible])
        for j, arm in enumerate(COUNT_ARMS):
            if scope == "full" and arm.startswith("ITS") and not usable.all():
                continue
            fields = exact_stats(keys[eligible, j], y[eligible])
            sst = fields["total_sse"]
            count.append(dict(dataset=name, arm=arm, scope=scope, rows=int(eligible.sum()), **fields,
                              within_sse_share=fields["within_sse"] / sst if sst > 0 else None,
                              variance_resolved_relative_to_D=(
                                  (reference["within_sse"] - fields["within_sse"]) / sst if sst > 0 else None)))
    return count


def encode_one(name, y, executor, output):
    n = len(y)
    start = monotonic()
    keys = np.full((n, 4), -1, dtype=np.int32)
    lookups = [{} for _ in COUNT_ARMS]
    matrices = np.zeros((n, 5, ARM_WIDTH), dtype=np.uint8)
    flags = np.zeros((n, 6), dtype=np.uint8)
    replay = np.zeros(2, dtype=np.int64)
    for offset, rows in executor.map(batch, [(name, i, min(i + 192, n)) for i in range(0, n, 192)]):
        for i, row in enumerate(rows, offset):
            exact, packed, *status, mismatch, d, du = row
            raw_d, raw_u, raw_its, raw_center = exact
            ids = (raw_d, (raw_d, raw_u), raw_its, raw_center)
            for j, (key, table) in enumerate(zip(ids, lookups)):
                if key is not None:
                    keys[i, j] = table.setdefault(key, len(table))
            matrices[i, 0], matrices[i, 1], matrices[i, 2:] = d, du, packed
            flags[i] = status
            replay += mismatch
        if (offset // 192) % 30 == 0 or offset + len(rows) == n:
            print(f"{name} {offset + len(rows)}/{n} rows", flush=True)
    usable = flags[:, 1] == 0
    path = output / f"{name}.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **{arm: matrices[:, j] for j, arm in enumerate(("D", "DU", *NEW_ARMS))},
                        flags=flags, target=y)
    os.replace(tmp, path)
    audit = dict(dataset=name, rows=n, complete_map=int(usable.sum()), complete_map_share=float(usable.mean()),
                 raw_complete_map=int(np.count_nonzero(flags[:, 0] == 0)),
                 folded_h_complete_map=int(np.count_nonzero(flags[:, 5] == 0)),
                 raw_explicit_h_rows=int(flags[:, 2].sum()), normalized_explicit_h_rows=int(flags[:, 3].sum()),
                 no_changed_atom=int(np.count_nonzero(usable & (flags[:, 4] == 0))),
                 d_replay_mismatches=int(replay[0]), du_replay_mismatches=int(replay[1]),
                 map_provenance=STATE["records"][name][1])
    for key, bit in FLAGS.items():
        audit[key] = int(np.count_nonzero(flags[:, 1] & bit))
        audit[f"raw_{key}"] = int(np.count_nonzero(flags[:, 0] & bit))
    return dict(sha256=digest(path), counts=summarize_counts(name, keys, y, usable),
                map_audit=audit, wall_seconds=monotonic() - start)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--jobs", type=int, required=True)
    args = cli.parse_args()
    output = args.root / "encoding"
    output.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    pins = Pins()
    values = B.prepare(pins)
    STATE["records"] = source_reactions(pins, values)
    signature = dict(request_commit=REQUEST, input_sha256=pins.hashes,
        code_sha256=digest(__file__), hydrogen_policy="retain source-explicit H in ITS", native_wl_path_sha256=digest(B.STATE["native"].__file__),
        package_versions={name: version(name) for name in ("synkit", "rdkit", "numpy", "pandas", "scipy")})
    plan_path = output / "ENCODING_PLAN.json"
    if plan_path.is_file():
        require(read(plan_path) == signature, "Encoding plan changed")
    else:
        write(plan_path, signature)
    results = {}
    start = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name in sorted(TARGETS, key=lambda key: len(values[key][1])):
            receipt = output / f"{name}.json"
            if receipt.is_file():
                result = read(receipt)
                require(digest(output / f"{name}.npz") == result["sha256"], f"Changed encoding {name}")
            else:
                result = encode_one(name, values[name][1], pool, output)
                write(receipt, result)
            results[name] = result
            print(name, result["map_audit"], flush=True)
    export(output / "map_audit.csv", [x["map_audit"] for x in results.values()])
    export(output / "counts.csv", [row for x in results.values() for row in x["counts"]])
    write(output / "ENCODING_COMPLETE.json", dict(plan_sha256=digest(plan_path), datasets=results,
          workers=args.jobs, wall_seconds=monotonic() - start,
          tables_sha256={name: digest(output / name) for name in ("map_audit.csv", "counts.csv")}))


if __name__ == "__main__":
    main()
