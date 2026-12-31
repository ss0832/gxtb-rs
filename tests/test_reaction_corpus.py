# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The readers, the exclusions and the choice of the RDB7 and TAE25 parts of the NN-xTB corpus."""
import argparse
import collections
import contextlib
import csv
import io
import itertools
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "scripts"))
import prepare_nn_corpus_reactions as rx  # noqa: E402

LOG = """ geometry={{angstrom;
{atoms}}}
 wf,spin=0,charge=0;}}
 Norm of t1 vector:      0.1      S-energy:     0.0      T1 diagnostic:  0.0500
 Norm of t1 vector:      0.1      S-energy:     0.0      T1 diagnostic:  {t1}
 !CCSD(T)-F12a total energy          {a}
 !CCSD(T)-F12b total energy          {b}
"""


def molecule_json(symbols, geometry, energy=0.4, triples=0.01, gap=0.2, charge=0.0, graph=((0, 1),)):
    return json.dumps(dict(symbols=symbols, geometry=geometry, molecular_charge=charge, molecular_multiplicity=1, extras={
        "tae@w1-f12": energy, "tae:frac[(T)]@w1-f12": triples, "singlet-triplet-gap-s0-t1@b3lyp/def2-tzvp": gap, "graph:all": list(graph)}))


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)

    def test_bonds_of_a_mapped_smiles(self):
        for smiles, expected in (
                ("[H:1][H:2]", {(1, 2)}),
                ("[C:1]([H:2])([H:3])=[O:4]", {(1, 2), (1, 3), (1, 4)}),
                ("[C:1]1([H:4])[C:2]([H:5])=[C:3]1[H:6]", {(1, 4), (1, 2), (2, 5), (2, 3), (1, 3), (3, 6)}),
                ("[c:1]%12[n:2][o:3]%12", {(1, 2), (2, 3), (1, 3)}),
                ("[N-:1]=[N+:2]=[C:3]([C@@H:4]#[N:5])/[H:6]", {(1, 2), (2, 3), (3, 4), (4, 5), (3, 6)}),
                ("[C:1]([C:2]([H:3])[O:4])[H:5].[O:7][H:6]", {(1, 2), (2, 3), (2, 4), (1, 5), (6, 7)}),
                ("[C:1]1[C:2]2[C:3]1[C:4]2", {(1, 2), (2, 3), (1, 3), (3, 4), (2, 4)})):
            with self.subTest(smiles=smiles):
                self.assertEqual(rx.bonds(smiles)[0], expected)
        for broken in ("[C:1]1[C:2]", "[C:1]([C:2]", "C[C:2]"):
            with self.subTest(smiles=broken), self.assertRaises(ValueError):
                rx.bonds(broken)

    def test_changed_bonds(self):
        self.assertEqual(rx.changed_bonds("[C:1]([H:2])=[O:3]", "[C-:1]#[O+:3][H:2]"), ["breaks C-H", "forms H-O"])
        self.assertEqual(rx.changed_bonds("[N:1][N:2]", "[N:2][N:1]"), [])
        self.assertEqual(rx.changed_bonds("[C:1]([H:2])[H:3]", "[C:1].[H:2][H:3]"), ["breaks C-H", "breaks C-H", "forms H-H"])

    def log(self, name, atoms, a, t1=0.01):
        text = "".join(f" {s} {x} 0.0 {k}\n" for k, (s, x) in enumerate(atoms))
        (self.root / name).write_text(LOG.format(atoms=text, t1=t1, a=a, b=a - 5))

    def test_energies_are_the_differences_of_the_logs(self):
        for products, energies in ((1, (-10.02,)), (2, (-4.0, -6.03)), (3, (-3.0, -3.5, -3.6))):
            with self.subTest(products=products):
                for old in self.root.glob("*.log"):
                    old.unlink()
                atoms = [("H", k / 10) for k in range(12)]
                self.log("r000007.log", atoms, -10.0)
                self.log("ts000007.log", atoms, -9.9, t1=0.015)
                size = 12 // products
                for k, energy in enumerate(energies):
                    self.log(f"p000007{'_' + str(k) if products > 1 else ''}.log", atoms[size * k:size * (k + 1)], energy)
                item = rx.read_reaction((self.root, dict(idx="7", rsmi="[H:1][H:2]", psmi="[H:1].[H:2]")))
                (_, barrier, high), (_, reaction, change) = item["rows"]
                self.assertEqual(barrier, [(0, -1), (1, 1)])
                self.assertAlmostEqual(high, 0.1 * 627.5094740631, places=6)
                self.assertEqual(reaction, [(0, -1)] + [(k, 1) for k in range(2, 2 + products)])
                self.assertAlmostEqual(change, (sum(energies) + 10.0) * 627.5094740631, places=6)
                self.assertEqual(item["t1"], 0.015)  # the last value of the largest species
        self.log("p000007.log", atoms[:2], -1.0)
        with self.assertRaises(ValueError):
            rx.read_reaction((self.root, dict(idx="7", rsmi="[H:1][H:2]", psmi="[H:1].[H:2]")))

    def test_an_atomization_energy_counts_every_atom(self):
        path = self.root / "abc.json"
        path.write_text(molecule_json(["O", "H", "H"], [0, 0, 0, 0, 1.4, 1.1, 0, -1.4, 1.1], 0.37, graph=((0, 1), (0, 2))))
        item = rx.read_molecule(path)
        (subset, terms, energy), = item["rows"]
        named = {"".join(item["species"][k].symbols): c for k, c in terms}
        self.assertEqual((subset, named), ("TAE25", {"OHH": -1, "H": 2, "O": 1}))
        self.assertAlmostEqual(energy, 0.37 * 627.5094740631, places=6)
        self.assertEqual({s.symbols[0]: s.multiplicity for s in item["species"] if s.nat == 1}, {"H": 2, "O": 3})
        self.assertAlmostEqual(item["species"][0].coords[1][1], 1.4 * 0.529177210903, places=9)  # bohr in the file
        self.assertEqual(item["features"], ["H-O", "H1", "O2"])
        # Molecules of one to all fifteen elements, each element once more than the one before.
        elements = sorted(rx.MULTIPLICITY)
        for n in range(1, 16):
            symbols = [s for k, s in enumerate(elements[:n], 1) for _ in range(2 * k)]
            path.write_text(molecule_json(symbols, [2.0 * v for k in range(len(symbols)) for v in (k, 0, 0)]))
            item = rx.read_molecule(path)
            terms = {item["species"][k].symbols[0]: c for k, c in item["rows"][0][1][1:]}
            self.assertEqual(terms, dict(collections.Counter(symbols)))
        # Hund's rule for every element of the set, and an electron count that allows it.
        shells = dict(H=1, Li=1, Be=0, B=1, C=2, N=3, O=2, F=1, Na=1, Mg=0, Al=1, Si=2, P=3, S=2, Cl=1)
        self.assertEqual(rx.MULTIPLICITY, {s: n + 1 for s, n in shells.items()})

    def test_doubtful_molecules_are_left_out_one_reason_at_a_time(self):
        good = dict(symbols=["H", "F"], geometry=[0, 0, 0, 0, 0, 1.7])
        for change, kept in (({}, True), (dict(triples=0.0349), True), (dict(triples=0.0351), False), (dict(triples=-0.04), False),
                             (dict(gap=0.051), True), (dict(gap=0.049), False), (dict(energy=None), False), (dict(triples=None), False),
                             (dict(gap=None), False), (dict(charge=1.0), False)):
            with self.subTest(change=change):
                path = self.root / "m.json"
                path.write_text(molecule_json(**{**good, **change}))
                self.assertEqual(rx.read_molecule(path) is not None, kept)

    def test_benchmark_molecules_and_compositions_stay_apart(self):
        structure = lambda symbols: rx.v2.Structure(symbols, [[0, 0, 1.1 * k] for k in range(len(symbols))], 0, 1, "x")
        chains = [list(c) for n in (2, 3, 4) for c in itertools.product("ONFC", repeat=n)
                  if c <= c[::-1] and sum(dict(O=8, N=7, F=9, C=6)[s] for s in c) % 2 == 0]
        # One benchmark molecule of each size in each split of each part of the corpus.
        held = {}
        places = itertools.product(("reactions", "noncovalent", "mgcdb84"), rx.v2.SPLITS)
        for (kind, split), chain in zip(places, [c for n in (2, 3, 4) for c in [c for c in chains if len(c) == n][:3]]):
            folder = self.root / "corpus" / kind / split / "S" / "structures"
            folder.mkdir(parents=True)
            (folder / "a.xyz").write_text(structure(chain).xyz("charge=0 multiplicity=1"))
            held["".join(chain)] = len(chain)
        items = [dict(name="".join(c), symbols=c, species=[structure(c)], features=[c[0]], rows=[("S", [(0, 1)], 1.0)]) for c in chains]
        for command, excluded in (("tae25", set(held)), ("rdb7", {c for c, n in held.items() if n >= 3})):
            with self.subTest(command=command):
                output = self.root / command
                with contextlib.redirect_stdout(io.StringIO()):
                    rx.build(items, argparse.Namespace(command=command, corpus=self.root / "corpus", output=output, count=10_000), "", "")
                names = {split: [row[0] for row in csv.reader((output / split / "S/reactions.csv").open())] for split in ("train", "validation")}
                chosen = {split: {n[1:].removesuffix("s0") for n in rows} for split, rows in names.items()}
                self.assertEqual(chosen["train"] & chosen["validation"], set())
                self.assertEqual(chosen["train"] | chosen["validation"], {"".join(c) for c in chains} - excluded)
                kinds = {split: {"".join(sorted(c)) for c in rows} for split, rows in chosen.items()}
                self.assertEqual(kinds["train"] & kinds["validation"], set())

    def test_rare_features_are_taken_first_at_every_size(self):
        items = [dict(name=f"a{k}", features=["common"]) for k in range(300)] + [dict(name=f"b{k}", features=["rare", "common"]) for k in range(6)]
        items += [dict(name=f"c{k}", features=["other"]) for k in range(60)]
        previous = []
        for count in range(0, 367, 3):
            chosen = rx.choose(items, count)
            names = [item["name"] for item in chosen]
            self.assertEqual(len(names), min(count, len(items)))
            self.assertEqual(len(set(names)), len(names))
            random = names[:count // 3]
            self.assertEqual(random[:len(previous)], previous)  # the random third grows and never changes
            previous = random
            # Each later pick had the largest gain of all that were left.
            seen = collections.Counter(f for item in chosen[:count // 3] for f in item["features"])
            left = [item for item in items if item["name"] not in set(random)]
            gain = lambda item: sum(1 / (1 + seen[f]) for f in item["features"]) / len(item["features"])
            for item in chosen[count // 3:]:
                self.assertAlmostEqual(gain(item), max(map(gain, left)), places=12)
                left.remove(item)
                seen.update(item["features"])


if __name__ == "__main__":
    unittest.main()
