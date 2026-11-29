#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Download the pinned raw sources of the NN-xTB training corpus.

Only bytes are fetched here: nothing is parsed, executed or converted (the
conversion into Rust dataset manifests is `prepare_nn_corpus.py`). Every file
lands under `<output>/raw/` and is recorded in `<output>/raw/sources.json` with
its URL, size, SHA256, licence and citation. The corpus is NOT distributed
with gxtb-rs; docs/nn-xtb.md §12 lists the sources.

The source set is the one the gfn2-rs NN-xTB corpus was built from (its
THIRD_PARTY_NOTICES.md §4), at the same pinned revisions where that notice
pins one: GMTKN55, the BOTNet datasets, the psi4 database files, MOR41, ACCDB
(W4-17) and rMD17. NIST CCCBDB has no bulk download and is fetched page by
page, rate-limited, by a separate step.
"""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

GMTKN55 = "8d485b37a1ca8837e395042671ca5ba4e0714691"   # branch v1 head
BOTNET = "29e6d467317e4b5967b7ea5cbee54de953fa0d45"    # main,
PSI4 = "b589d3c5faac56976b13bac7b3551419d58b7905"      # as pinned by gfn2-rs
MOR41 = "089ca8ea4b350e2024a2ed013aed4927cda72b9f"     # main, as pinned by gfn2-rs
ACCDB = "bd1f68947daab2370edccd4339cc0390dc562c29"     # master,

CITATIONS = {
    "GMTKN55": ("CC-BY-4.0", "L. Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017), "
                "doi:10.1039/C7CP04913G; per-subset references in the source tree"),
    "BOTNet": ("MIT", "I. Batatia et al., arXiv:2205.06643; D. P. Kovacs et al., "
               "J. Chem. Theory Comput. 17, 7696 (2021), doi:10.1021/acs.jctc.1c00647"),
    "psi4": ("LGPL-3.0", "psi4 share/psi4/databases; S22: P. Jurecka et al., PCCP 8, 1985 (2006) and "
             "M. S. Marshall et al., J. Chem. Phys. 135, 194102 (2011); S66/S66x8: J. Rezac et al., "
             "J. Chem. Theory Comput. 7, 2427 (2011); S22x5: L. Grafova et al., J. Chem. Theory "
             "Comput. 6, 2365 (2010); NBC10 and HBC6: see the database files"),
    "MOR41": ("no licence declared (cited numerical facts)", "S. Dohm et al., J. Chem. Theory "
              "Comput. 14, 2596 (2018), doi:10.1021/acs.jctc.7b01183"),
    "ACCDB": ("GPL-3.0", "P. Morgante, R. Peverati, J. Comput. Chem. 40, 839 (2019); W4-17: "
              "A. Karton et al., J. Comput. Chem. 38, 2063 (2017), doi:10.1002/jcc.24854"),
    "rMD17": ("CC0", "A. S. Christensen, O. A. von Lilienfeld, Mach. Learn.: Sci. Technol. 1, "
              "045018 (2020), doi:10.1088/2632-2153/abba6f; figshare doi:10.6084/m9.figshare.12672038"),
}

BOTNET_FILES = [
    "dataset_ethanol/train.xyz", "dataset_ethanol/train_eth_meth.xyz",
    "dataset_ethanol/test_MD.xyz",
    "dataset_acac/train_300K.xyz", "dataset_acac/train_600K.xyz",
    "dataset_acac/test_MD_300K.xyz",
    "dataset_3BPA/train_300K.xyz", "dataset_3BPA/train_mixedT.xyz",
    "dataset_3BPA/test_300K.xyz",
    "LICENSE",
]
PSI4_DATABASES = ["S22", "S66", "S66by8", "S22by5", "NBC10", "HBC6"]
RMD17_FILES = {  # figshare file id -> name (article 12672038)
    "24013628": "readme.txt",
    "62265733": "rmd17_ethanol.npz",
    "62265763": "splits.zip",
}


def sources():
    items = [("GMTKN55", f"https://codeload.github.com/grimme-lab/GMTKN55/tar.gz/{GMTKN55}",
              "gmtkn55.tar.gz")]
    items += [("BOTNet", f"https://raw.githubusercontent.com/davkovacs/BOTNet-datasets/{BOTNET}/{name}",
               f"botnet/{name}") for name in BOTNET_FILES]
    items += [("psi4", f"https://raw.githubusercontent.com/psi4/psi4/{PSI4}/psi4/share/psi4/databases/{name}.py",
               f"psi4/{name}.py") for name in PSI4_DATABASES]
    items += [("MOR41", f"https://codeload.github.com/grimme-lab/benchmark-MOR41/tar.gz/{MOR41}",
               "mor41.tar.gz"),
              ("ACCDB", f"https://codeload.github.com/peverati/ACCDB/tar.gz/{ACCDB}", "accdb.tar.gz")]
    items += [("rMD17", f"https://ndownloader.figshare.com/files/{file_id}", f"rmd17/{name}")
              for file_id, name in RMD17_FILES.items()]
    return items


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "gxtb-rs corpus fetch"})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(data)
        temporary.replace(path)
        time.sleep(1.0)  # one request at a time, spaced
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()
    raw = args.output.resolve() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for origin, url, relative in sources():
        size, digest = fetch(url, raw / relative)
        licence, citation = CITATIONS[origin]
        records.append(dict(origin=origin, url=url, path=relative, bytes=size, sha256=digest,
                            licence=licence, citation=citation))
        print(f"{origin:8s} {size:>12d} {digest[:16]} {relative}", flush=True)
    (raw / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"{len(records)} files, {sum(r['bytes'] for r in records)} bytes")


if __name__ == "__main__":
    main()
