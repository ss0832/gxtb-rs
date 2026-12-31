# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The reader and the sampling rules of the SPICE part of the NN-xTB corpus."""
import argparse
import collections
import itertools
import json
import pathlib
import pickle
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "scripts"))
import prepare_nn_corpus_spice as spice  # noqa: E402
from hdf5_slices import Slice  # noqa: E402

BASE = 4096
NAMES = ("atomic_numbers", "conformations")
OTHER = ("energy", "conformations", "atomic_numbers", "charges")


class File:
    """Just enough of HDF5 (superblock 0) to place groups at will."""

    def __init__(self):
        self.data = bytearray()

    def put(self, raw):
        address = BASE + len(self.data)
        self.data += raw + b"\0" * (-len(raw) % 8)
        return address

    def dataset(self, array):
        kind = 0 if array.dtype.kind == "i" else 1
        size = array.dtype.itemsize
        raw = self.put(array.tobytes())
        space = bytes([1, array.ndim, 0, 0, 0, 0, 0, 0]) + struct.pack(f"<{array.ndim}Q", *array.shape)
        type_ = bytes([0x10 | kind, 8 if kind == 0 else 0, 0, 0]) + struct.pack("<I", size) + bytes(16)
        layout = bytes([3, 1]) + struct.pack("<QQ", raw, array.nbytes) + bytes(6)
        body = b"".join(struct.pack("<HHBxxx", k, len(m), 0) + m for k, m in ((1, space), (3, type_), (8, layout)))
        return self.put(struct.pack("<BxHII4x", 1, 3, 1, len(body)) + body)

    def heap(self, names=NAMES):
        text = b"\0" * 8 + b"".join(n.encode() + b"\0" * (8 - len(n) % 8) for n in names)
        data = self.put(text)
        return self.put(b"HEAP" + bytes(4) + struct.pack("<QQQ", len(text), 2**64 - 1, data))

    def tree(self, headers, names=NAMES):
        """`headers` in the order of `names`; the file lists them by name."""
        offsets = [8 + sum(8 * (len(n) // 8 + 1) for n in names[:k]) for k in range(len(names))]
        order = sorted(range(len(names)), key=lambda k: names[k])
        offsets, headers = [offsets[k] for k in order], [headers[k] for k in order]
        snod = self.put(b"SNOD\1\0" + struct.pack("<H", len(headers))
                        + b"".join(struct.pack("<QQ", o, h) + bytes(24) for o, h in zip(offsets, headers)))
        return self.put(b"TREE\0\0" + struct.pack("<HQQ", 1, 2**64 - 1, 2**64 - 1) + struct.pack("<QQQ", 0, snod, offsets[-1]))


def molecule(atoms, seed):
    rng = np.random.default_rng(seed)
    return np.arange(1, atoms + 1, dtype="<i2"), rng.normal(size=(2, atoms, 3)).astype("<f4")


class ReaderTests(unittest.TestCase):
    def read(self, file):
        data = Slice(bytes(file.data), BASE)
        return [[data.dataset(entries[name])[0] for name in NAMES] for _, entries in data.groups()]

    def test_every_molecule_is_found_when_the_trees_and_heaps_are_not_in_pairs(self):
        # Small molecules lie like this: several trees in a row, then their heaps.
        # Reading each heap with the tree nearest to it returned the last molecule three times.
        file, molecules = File(), [molecule(n, n) for n in (2, 3, 6)]
        headers = [[file.dataset(a) for a in m] for m in molecules]
        for h in headers:
            file.tree(h)
        for _ in headers:
            file.heap()
        found = self.read(file)
        self.assertEqual([len(z) for z, _ in found], [2, 3, 6])
        for (z, x), (z0, x0) in zip(found, molecules):
            np.testing.assert_array_equal(z, z0)
            np.testing.assert_array_equal(x, x0)

    def test_a_range_with_two_sets_of_names_gives_each_molecule_its_own(self):
        # The end of one data set and the start of one with other fields, in either order.
        for first, second in ((NAMES, OTHER), (OTHER, NAMES)):
            with self.subTest(first=first):
                file, expected = File(), []
                for names, sizes in ((first, (3, 5)), (second, (4, 2, 7))):
                    for n in sizes:
                        z, x = molecule(n, n)
                        data = dict(atomic_numbers=z, conformations=x, energy=x[:, 0, 0] + 1, charges=x[0] - 1)
                        file.tree([file.dataset(data[name]) for name in names], names)
                        expected.append({name: data[name] for name in names})
                    file.heap(names)
                data = Slice(bytes(file.data), BASE)
                found = [{name: data.dataset(header)[0] for name, header in entries.items()} for _, entries in data.groups()]
                self.assertEqual([sorted(f) for f in found], [sorted(e) for e in expected])
                for f, e in zip(found, expected):
                    for name in e:
                        np.testing.assert_array_equal(f[name], e[name])

    def test_a_molecule_whose_data_lie_outside_the_range_is_an_error_and_not_another_molecule(self):
        file = File()
        far = File()
        far.data = bytearray(10_000)
        file.tree([far.dataset(a) for a in molecule(4, 1)])
        file.heap()
        with self.assertRaises(EOFError):
            self.read(file)


class SamplingTests(unittest.TestCase):
    def test_net_charge_counts_the_formal_charges_and_no_bonds(self):
        for smiles, charge in (("[Na+:1].[Cl-:2]", 0), ("[Li+:1].[K+:2]", 2), ("[H:3][O-:1]", -1), ("[Ca+2:1].[O:2]([H:3])[H:4]", 2),
                               ("[Mg+2:1]", 2), ("[C:1]-[C:2]", 0), ("[H:3][N+:1]([H:4])([H:5])[C:2](=[O:6])[O-:7]", 0)):
            with self.subTest(smiles=smiles):
                self.assertEqual(spice.net_charge(smiles), charge)

    def test_energies_refer_to_the_lowest_conformation_and_steep_ones_are_left_out(self):
        z = np.array([8, 1, 1])
        water = np.array([[0, 0, 0.22], [0, 1.43, -0.88], [0, -1.43, -0.88]])
        x = np.stack([water * f for f in (1.0, 1.01, 1.02, 1.03, 1.04)])
        energy = np.array([-76.40, -76.43, -76.42, -76.41, -99.0])
        gradient = np.zeros_like(x)
        gradient[4, 0, 0] = 0.3
        row = dict(atomic_numbers=z, conformations=x, dft_total_energy=energy, dft_total_gradient=gradient,
                   smiles="[H:2][O:1][H:3]")
        item = spice.prepare((row, 2, 1, 7, 2))
        self.assertEqual(item["charge"], 0)
        energies = sorted(e for _, e in item["picks"])
        self.assertAlmostEqual(energies[-1], 0.03 * 627.509474, places=3)  # the highest one that is kept
        self.assertTrue(all(0 < e < 19 for e in energies))
        self.assertEqual(len(item["frames"]), 1)
        self.assertIsNone(spice.prepare((dict(row, conformations=x[4:], dft_total_energy=energy[4:], dft_total_gradient=gradient[4:]), 2, 1, 7, 2)))

    def test_every_stage_has_the_same_composition_and_only_the_first_is_held_out(self):
        rng = np.random.default_rng(3)
        sizes = {"A": 31, "B": 7, "C": 1, "D": 2, "E": 12}
        kept = [(name, f"{name}{i}", dict(family=f"f{name}{i}")) for name, n in sizes.items() for i in range(n)]
        split_of = {item["family"]: rng.choice(["train", "train", "train", "validation", "test"]) for _, _, item in kept}
        for count in range(1, 6):
            with self.subTest(stages=count):
                stages = spice.deal(kept, split_of, count)
                self.assertEqual(sorted(k[1] for s in stages for k in s), sorted(k[1] for k in kept))
                records = [dict(molecules=[dict(subset=n, smiles=s, split=split_of[i["family"]]) for n, s, i in stage]) for stage in stages]
                counts = spice.check_stages(records)
                for name in sizes:
                    total = sum(split_of[i["family"]] == "train" for n, _, i in kept if n == name)
                    row = counts.get(name, [0] * count)
                    self.assertEqual(sum(row), total)
                    self.assertLessEqual(max(row) - min(row), 1)
                self.assertTrue(all(split_of[k[2]["family"]] == "train" for s in stages[1:] for k in s))

    def test_a_later_batch_adds_other_molecules_and_leaves_the_held_out_sets_as_they_are(self):
        rng, rows = np.random.default_rng(1), []
        for name in ("SPICE Ion Pairs", "SPICE DES Monomers"):
            for n in (2, 3, 4):
                for z in itertools.combinations_with_replacement((2, 10, 18, 36), n):
                    x = 6.0 * np.arange(n)[None, :, None] * np.array([0, 0, 1.0]) + 0.1 * rng.normal(size=(4, n, 3))
                    rows.append(dict(subset=name, smiles=f"{name}{z}", atomic_numbers=np.array(z), conformations=x,
                                     dft_total_energy=rng.normal(size=4) * 1e-3, dft_total_gradient=np.zeros_like(x)))
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for kind, split in itertools.product(("reactions", "noncovalent", "mgcdb84", "atlas"), ("validation", "test")):
                (root / "corpus" / kind / split).mkdir(parents=True)
            (root / "slices/a").mkdir(parents=True)
            (root / "slices/a/0.pkl").write_bytes(pickle.dumps(rows))
            (root / "none").mkdir()
            (root / "none/provenance.json").write_text('{"molecules": []}')
            def run(known, output, **options):
                spice.extend(argparse.Namespace(slices=root / "slices", corpus=root / "corpus", known=known, output=root / output,
                                                **{"stages": 2, "train_only": False, **options}))
                return [json.loads(p.read_text())["molecules"] for p in sorted(root.glob(f"{output}_[0-9]/provenance.json"))]
            plan = dict(spice.PLAN)
            spice.PLAN.update({"SPICE_ions": (25, 2, 1), "SPICE_small": (30, 2, 1)})
            try:
                first = run([root / "none"], "a")
                known = [root / "none", root / "a_1", root / "a_2"]
                second = run(known, "b", train_only=True)
                third = run(known + [root / "b_1", root / "b_2"], "c", train_only=True, stages=1)
            finally:
                spice.PLAN.update(plan)
            batches = [m for part in (first, second, third) for m in part]
            names = [m["smiles"] for part in batches for m in part]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(sum(map(len, first)), 55)
            self.assertEqual({m["split"] for m in first[0]}, {"train", "validation", "test"})
            splits = collections.defaultdict(set)
            for number, part in enumerate(batches):
                for m in part:
                    splits[m["smiles"].split("(")[1]].add(m["split"])  # the family: the same atoms, whatever the subset
                    self.assertTrue(number == 0 or m["split"] == "train")
            self.assertEqual({len(s) for s in splits.values()}, {1})
            for batch in ("b_1", "b_2", "c_1"):
                self.assertEqual([p.name for p in sorted((root / batch).iterdir()) if p.is_dir()], ["train"])
            # Whatever the later batches left out would have been held out.
            left = {r["smiles"] for r in rows} - set(names)
            self.assertTrue(left)
            for r in rows:
                if r["smiles"] in left:
                    item = spice.prepare((r, 2, 1, 1, 2))
                    self.assertNotEqual(spice.split_of_family(item["family"]), "train")

    def test_the_check_of_the_stages_sees_each_fault(self):
        def record(*molecules):
            return dict(molecules=[dict(subset=n, smiles=s, split=split) for n, s, split in molecules])
        good = [record(("A", "1", "train"), ("A", "2", "test")), record(("A", "3", "train")), record(("A", "4", "train"))]
        self.assertEqual(spice.check_stages(good), {"A": [1, 1, 1]})
        for place in range(3):
            for fault, message in ((("A", "1", "train"), "is in stages"), (("A", "9", "validation"), "held out"), (("B", "9", "train"), None)):
                records = [dict(molecules=list(r["molecules"])) for r in good]
                records[place]["molecules"].append(dict(subset=fault[0], smiles=fault[1], split=fault[2]))
                if message is None or place == 0 and message == "held out":
                    spice.check_stages(records)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        spice.check_stages(records)
        with self.assertRaisesRegex(ValueError, "training molecules"):
            spice.check_stages(good[:2] + [record(("A", "4", "train"), ("A", "5", "train"), ("A", "6", "train"))])

    def test_merging_keeps_every_reaction_in_one_subset_with_its_own_structures(self):
        with tempfile.TemporaryDirectory() as root:
            root = pathlib.Path(root)
            manifests = []
            for part, energy in (("a", 1.0), ("b", 2.0)):
                (root / part / "s").mkdir(parents=True)
                for name in ("x", "y"):
                    (root / part / "s" / f"{name}.xyz").write_text(f"1\n{part}{name}\nH 0 0 0\n")
                (root / part / "r.csv").write_text(f"x,1,y,-1,{energy}\n")
                (root / part / "m.toml").write_text('[[subset]]\nname = "S"\nstructures = "s"\nreactions = "r.csv"\n')
                manifests.append(root / part / "m.toml")
            counts = spice.merge_manifests(manifests, root / "all")
            self.assertEqual(counts, {"S": 2})
            (name, structures, table), = spice.read_manifest(root / "all" / "manifest.toml")
            rows = [line.split(",") for line in table.read_text().split()]
            self.assertEqual([float(r[-1]) for r in rows], [1.0, 2.0])
            for row, part in zip(rows, "ab"):
                self.assertEqual([(structures / f"{n}.xyz").read_text().split()[1] for n in row[:-1:2]], [f"{part}x", f"{part}y"])


if __name__ == "__main__":
    unittest.main()
