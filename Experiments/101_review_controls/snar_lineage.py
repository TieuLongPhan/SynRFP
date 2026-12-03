"""Reproduce the SNAr source lineage using the pinned author and benchmark releases."""

from argparse import ArgumentParser
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import zipfile

from rdkit import Chem, RDLogger

JORNERS = {
    "full": "SC-012-D0SC04896H-s050.csv",
    "nonmissing": "SC-012-D0SC04896H-s149.csv",
    "modelled": "SC-012-D0SC04896H-s115.csv",
}
HEID_COMMIT = "74094e26f42538ea7b7139e4db20abf80e5f0b38"
SYNRXN_COMMIT = "e7c03766bd6a405da468e281d922cf1beccdd56a"
TARGET = "Activation Free Energy (kcalmol-1)"
FEATURES = [f"pc_{i}" for i in range(1, 6)] + ["activation_energy_qh_grimme_ts"]
PINNED = {
    "jorner_supplement": "ce339248e5d4db6c3939624d08e5a7fdf8a83bcff8f3ddb0543721638641aa8e",
    "heid_snar_tar_gz": "0fd7715a6334ae82ea19a9c3e0d97190518c14c756a3c31f8d1e6b05f63f0652",
    "synrxn_snar_csv_gz": "df8df5b8bc8b74910c7fe9960a8dd200182c5ef1bf91de906286cb71bfe60bcd",
}


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("cp1252"))))


def digest(data):
    return sha256(data).hexdigest()


def canonical_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid source SMILES")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def canonical_reaction(reaction):
    left, right = reaction.split(">>")
    return canonical_molecule(left), canonical_molecule(right)


def condition(reaction, solvent, temperature):
    return canonical_reaction(reaction), canonical_molecule(solvent), Decimal(temperature)


def feature_key(r):
    return (
        round(Decimal(r["exp_activation_energy"]), 2),
        *(round(Decimal(r[k]), 8) for k in FEATURES),
    )


def run(jorner, heid, synrxn, old_dir):
    rdkit = Chem.rdBase.rdkitVersion
    archives = {k: path.read_bytes() for k, path in zip(PINNED, (jorner, heid, synrxn))}
    assert {k: digest(v) for k, v in archives.items()} == PINNED
    with zipfile.ZipFile(jorner) as archive:
        member_bytes = {k: archive.read(name) for k, name in JORNERS.items()}
    full, nonmissing, modelled = (rows(member_bytes[k]) for k in JORNERS)
    available = [r for r in full if r[TARGET].strip()]
    missing = [r for r in full if not r[TARGET].strip()]
    assert len(full) == 518 and len(available) == len(nonmissing) == 503
    assert len(missing) == 15 and all(r["Model_Flag"] == "missing data" for r in missing)

    import gzip

    rxn_rows = rows(gzip.decompress(archives["synrxn_snar_csv_gz"]))
    assert len(rxn_rows) == len(available)
    for i, (author, model_input) in enumerate(zip(available, rxn_rows, strict=True), 1):
        assert model_input["r_id"] == f"snar_{i}"
        assert author["Reaction SMILES"] == model_input["rxn"]
        assert Decimal(author[TARGET]) == Decimal(model_input["ea"])

    # The author's 503-row table also carries the release's solvent structures.
    modelling_raw = defaultdict(list)
    for f, n in zip(available, nonmissing, strict=True):
        assert canonical_reaction(f["Reaction SMILES"]) == canonical_reaction(n["reaction_smiles"])
        assert Decimal(f[TARGET]) == Decimal(n["activation_energy"])
        assert Decimal(f["Temp (K)"]) == Decimal(n["temperature"])
        if f["Model_Flag"] == "modelled":
            key = condition(n["reaction_smiles"], n["solvent_smiles"], n["temperature"])
            modelling_raw[key].append((int(f["Entry"]), Decimal(f[TARGET])))

    direct = 0
    averaged = []
    for m in modelled:
        key = condition(m["reaction_smiles_orig"], m["solvent"], m["temperature"])
        observations = modelling_raw.pop(key)
        observed = Decimal(m["exp_activation_energy"])
        assert observed == sum(v for _, v in observations) / len(observations)
        if len(observations) == 1:
            direct += 1
        else:
            assert len(observations) == 2
            averaged.append({
                "author_entry_ids": [i for i, _ in observations],
                "source_activation_energies": [str(v) for _, v in observations],
                "mean_model_activation_energy": str(observed),
            })
    assert not modelling_raw and direct == 440 and len(averaged) == 3

    membership = {}
    mapped = []
    with tarfile.open(heid) as archive:
        for split in ("train", "val", "test"):
            names = [f"aam_{split}.csv", f"features_{split}.csv"]
            bytes_by_name = {
                name: archive.extractfile(f"snar/fold_0/{name}").read() for name in names
            }
            for name, data in bytes_by_name.items():
                assert (old_dir / name).read_bytes() == data
                membership[name] = digest(data)
            a, f = (rows(bytes_by_name[name]) for name in names)
            mapped.extend(x | y for x, y in zip(a, f, strict=True))

    old_keys = {feature_key(r): r["AAM"] for r in mapped}
    author_keys = {feature_key(r): r["reaction_smiles"] for r in modelled}
    assert len(mapped) == len(modelled) == len(old_keys) == len(author_keys) == 443
    assert old_keys.keys() == author_keys.keys()
    n_chemistry_matches = sum(
        canonical_reaction(old_keys[k]) == canonical_reaction(author_keys[k]) for k in old_keys
    )
    return {
        "author_full_rows": len(full),
        "author_model_flags": dict(Counter(r["Model_Flag"] for r in full)),
        "missing_activation_energy_rows": len(missing),
        "synrxn_nonmissing_verified_same_order_reaction_and_target": len(rxn_rows),
        "synrxn_release_commit": SYNRXN_COMMIT,
        "heid_release_commit": HEID_COMMIT,
        "author_model_single_measurement_rows": direct,
        "author_model_same_condition_means": averaged,
        "heid_unique_experimental_energy_solvent_pcs_and_computed_energy_matches": len(old_keys),
        "heid_author_canonical_reaction_matches_within_model_cohort": n_chemistry_matches,
        "rdkit_version": rdkit,
        "archives_sha256": PINNED,
        "jorner_members_sha256": {JORNERS[k]: digest(v) for k, v in member_bytes.items()},
        "heid_fold_0_members_sha256": membership,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("jorner_supplement", "heid_snar_tar_gz", "synrxn_snar_csv_gz", "heid_fold_0", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    result = run(args.jorner_supplement, args.heid_snar_tar_gz, args.synrxn_snar_csv_gz, args.heid_fold_0)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
