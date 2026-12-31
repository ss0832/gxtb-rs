#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Generate THIRD_PARTY_NOTICES.md for the Rust dependency closure.

The published artifacts (the `gxtb-rs` binary and the `gxtb_rs` extension
module) STATICALLY LINK their Rust dependencies, so every artifact is a copy of
a substantial portion of each crate below, and the MIT/BSD/Apache notice
requirements attach to that copy. This script walks `cargo metadata`, collects
what each crate actually ships, checks that the SPDX licences it DECLARES are
carried by those files, and fills the gaps with canonical text labelled as
canonical.

Usage, from the crate root:

    python3 tools/scripts/gen_third_party_notices.py . THIRD_PARTY_NOTICES.md

`tests/attribution.rs` fails when the result does not cover every crate in
`Cargo.lock`, so a new dependency cannot ship unattributed.
"""
import hashlib
import io
import json
import os
import re
import subprocess
import sys

# Prefixes of files a crate may ship notices in. PREFIX matching, not an exact
# list: `faer` ships COPYING.EIGEN.MPL2 / COPYING.LAPACK.BSD /
# COPYING.SUITE_SPARSE.*.BSD -- the notices of the upstreams it vendors, which
# an exact-name match silently dropped when this script was first written.
NOTICE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")

# A licence is COVERED by a bundled file when that file contains the sentence
# the licence is recognised by. Deliberately the PERMISSION GRANT itself, not a
# title: a stub that merely NAMES a licence does not carry the grant that the
# notice requirement is about, and titles were not enough -- `shlex` ships a
# 565-byte LICENSE-APACHE that says "Licensed under the Apache License, Version
# 2.0 ... You may obtain a copy of the License at <url>" and nothing more,
# which an "apache license" fingerprint accepted as the Apache text. Only the
# fact that `shlex` is `MIT OR Apache-2.0` and carries a real MIT file kept
# that from dropping a notice.
#
# Matching runs against a WHITESPACE-COLLAPSED, lower-cased copy of each file
# (see `normalize`), because every one of these grants is line-wrapped in the
# canonical text -- Apache-2.0's spans three lines, MPL-2.0's two -- so a
# multi-word needle cannot be matched against the raw bytes.
FINGERPRINTS = {
    "GPL-3.0-or-later": "you may convey verbatim copies of the program's source code",
    "MIT": "permission is hereby granted, free of charge",
    "MIT-0": "permission is hereby granted, free of charge",
    "Apache-2.0": (
        "hereby grants to you a perpetual, worldwide, non-exclusive, "
        "no-charge, royalty-free, irrevocable copyright license"
    ),
    # The additional permission of `Apache-2.0 WITH LLVM-exception`. It is a
    # term of the licence, not an alternative to it, so it needs its own text
    # and its own check -- see `_parse_atom` on why WITH is an AND.
    "LLVM-exception": "llvm exceptions to the apache 2.0 license",
    "BSD-2-Clause": "redistributions in binary form must reproduce",
    "BSD-3-Clause": "redistributions in binary form must reproduce",
    "MPL-2.0": (
        "each contributor hereby grants you a world-wide, royalty-free, "
        "non-exclusive license"
    ),
    "ISC": "permission to use, copy, modify, and/or distribute",
    "0BSD": "permission to use, copy, modify, and/or distribute",
    "Unlicense": "free and unencumbered software released into the public domain",
    "Zlib": "altered source versions must be plainly marked",
    "CC0-1.0": "overtly, fully, permanently, irrevocably and unconditionally waives",
    "BSL-1.0": (
        "permission is hereby granted, free of charge, to any person or "
        "organization obtaining a copy"
    ),
    "Unicode-3.0": "copy of data files and any associated documentation",
    "NCSA": "to deal with the software without restriction",
}

MIT_TEMPLATE = """MIT License

Copyright (c) {holders}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""

TEMPLATES = {"MIT": MIT_TEMPLATE, "MIT-0": MIT_TEMPLATE}


def run_cargo(root, *args):
    env = {**os.environ}
    env["PATH"] = env.get("PATH", "") + os.pathsep + os.path.expanduser("~/.cargo/bin")
    done = subprocess.run(["cargo", *args], cwd=root, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        sys.stderr.write(done.stderr[-4000:])
        raise SystemExit(f"cargo {' '.join(args)} failed")
    return done.stdout


def closure(meta):
    """Package ids reachable from the root over NORMAL and BUILD edges.

    Dev edges are excluded: a `dev-dependencies` crate is linked only into test
    binaries, which are not published. Build edges ARE followed, so proc macros
    and build scripts appear (marked); their own code is not linked, only their
    output is, and reproducing their notices costs nothing.
    """
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen, stack, kinds = set(), [root], {}
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes.get(pid, {}).get("deps", []):
            dep_kinds = {k.get("kind") for k in dep.get("dep_kinds", [])}
            if dep_kinds and dep_kinds <= {"dev"}:
                continue
            kinds.setdefault(dep["pkg"], set()).update(dep_kinds)
            stack.append(dep["pkg"])
    seen.discard(root)
    return seen, kinds


def notice_files(manifest_path):
    """(filename, text) for every notice-ish file beside a crate's manifest."""
    directory = os.path.dirname(manifest_path)
    found = []
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return found
    for name in entries:
        if not name.upper().startswith(NOTICE_PREFIXES):
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            with io.open(path, encoding="utf-8", errors="replace") as handle:
                text = handle.read().strip()
        except OSError:
            continue
        if text:
            found.append((name, text))
    return found


def normalize(text):
    """Lower-cased with every run of whitespace collapsed to one space.

    Every canonical licence grant is line-wrapped, at a width that differs
    between copies, so a sentence-length fingerprint can only be matched
    against a normalized form.
    """
    return " ".join(text.lower().split())


def covered(spdx_id, texts):
    """Does a bundled text carry this licence's own permission grant?

    `None` means the generator cannot judge -- an unknown licence id, which the
    caller must surface rather than guess about.
    """
    needle = FINGERPRINTS.get(spdx_id)
    if needle is None:
        return None
    return any(needle in normalize(text) for _name, text in texts)


def _tokenize(expression):
    """SPDX tokens: parentheses, operators and licence ids.

    The legacy `MIT/Apache-2.0` spelling means OR, so `/` becomes one.
    """
    out = []
    for raw in re.split(r"([()\s/])", expression or ""):
        token = raw.strip()
        if not token:
            continue
        out.append("OR" if token == "/" else token)
    return out


def _parse(tokens, position=0):
    """(node, next position) for an OR-level expression (lowest precedence)."""
    node, position = _parse_and(tokens, position)
    while position < len(tokens) and tokens[position].upper() == "OR":
        right, position = _parse_and(tokens, position + 1)
        node = ("or", node, right)
    return node, position


def _parse_and(tokens, position):
    node, position = _parse_atom(tokens, position)
    while position < len(tokens) and tokens[position].upper() == "AND":
        right, position = _parse_atom(tokens, position + 1)
        node = ("and", node, right)
    return node, position


def _parse_atom(tokens, position):
    if position >= len(tokens):
        return ("id", ""), position
    if tokens[position] == "(":
        node, position = _parse(tokens, position + 1)
        if position < len(tokens) and tokens[position] == ")":
            position += 1
        return node, position
    node = ("id", tokens[position])
    position += 1
    # `Apache-2.0 WITH LLVM-exception` is ONE licence plus an additional
    # permission: both texts have to travel with the copy, so WITH is an AND.
    # It used to fall out of the id list as unfingerprintable prose, and the
    # script then PRINTED that the leftover ids were "choices only, so no
    # notice is missing" -- a claim it had not checked, and one that was false
    # for exactly this shape (`target-lexicon` declares it with no OR at all).
    while position < len(tokens) and tokens[position].upper() == "WITH":
        exception = tokens[position + 1] if position + 1 < len(tokens) else ""
        node = ("and", node, ("id", exception))
        position += 2
    return node, position


def _evaluate(node, texts):
    """`(state, needed, unjudgeable)` for one parsed expression node.

    `state` is three-valued: `True`/`False`, or `None` when the answer turns on
    an id this generator has no fingerprint for. `needed` lists ids whose text
    would have to be supplied to satisfy the node; `unjudgeable` those that
    both cannot be decided AND would change the answer if they could be.
    """
    if node[0] == "id":
        lid = node[1]
        state = covered(lid, texts)
        if state is None:
            return None, [lid], [lid]
        return state, ([] if state else [lid]), []
    left_state, left_needed, left_unknown = _evaluate(node[1], texts)
    right_state, right_needed, right_unknown = _evaluate(node[2], texts)
    if node[0] == "and":
        # Every conjunct must hold. `(MIT OR Apache-2.0) AND Unicode-3.0` used
        # to be read as a pure choice -- the old `is_choice` only looked for
        # " OR " ANYWHERE in the string -- so a crate carrying only its MIT
        # file would have had the Unicode-3.0 notice silently dropped.
        if left_state is False or right_state is False:
            state = False
        elif left_state is None or right_state is None:
            state = None
        else:
            state = True
        return state, left_needed + right_needed, left_unknown + right_unknown
    # OR: carrying any one alternative IN FULL satisfies the requirement.
    if left_state is True or right_state is True:
        return True, [], []
    # Nothing is covered yet, but a branch the generator CAN judge is a branch
    # it can also supply canonical text for, so prefer it over declaring the
    # whole choice undecidable. `r-efi` is the live case: it declares
    # `MIT OR Apache-2.0 OR LGPL-2.1-or-later`, ships no notice file at all,
    # and is discharged by the canonical MIT text -- the unfingerprintable
    # LGPL branch is genuinely irrelevant there.
    if left_state is False:
        return False, left_needed, []
    if right_state is False:
        return False, right_needed, []
    # Every alternative is unjudgeable: that is a question for a human.
    return None, left_needed + right_needed, left_unknown + right_unknown


def _dedupe(ids):
    out = []
    for lid in ids:
        if lid and lid not in out:
            out.append(lid)
    return out


def gaps(expression, texts):
    """(uncovered, unjudgeable) SPDX ids for a crate's bundled files.

    Both lists are empty when the expression is satisfied. `unjudgeable` is
    never a reassurance: an id lands there only when the answer DEPENDS on it,
    and `collect` turns that into an Unresolved row so a human decides.
    """
    tokens = _tokenize(expression)
    if not tokens:
        return [], []
    node, _ = _parse(tokens, 0)
    state, needed, unknown = _evaluate(node, texts)
    if state is True:
        return [], []
    unknown = _dedupe(unknown)
    return _dedupe([lid for lid in needed if lid not in unknown]), unknown


def holders(pkg):
    names = [re.sub(r"\s*<[^>]*>", "", a).strip() for a in (pkg.get("authors") or [])]
    names = [n for n in names if n]
    return ", ".join(names) if names else f"the {pkg['name']} authors"


def collect(root):
    meta = json.loads(run_cargo(root, "metadata", "--format-version", "1", "--all-features"))
    packages = {p["id"]: p for p in meta["packages"]}
    ids, kinds = closure(meta)

    crates, unresolved = [], []
    for pid in ids:
        pkg = packages[pid]
        texts = notice_files(pkg["manifest_path"])
        spdx = pkg.get("license") or ""
        uncovered, unknown = gaps(spdx, texts)
        added = []
        for lid in uncovered:
            template = TEMPLATES.get(lid)
            if template is None:
                continue
            texts = texts + [(
                f"{lid} (canonical text: the published tarball carries no {lid} file)",
                template.format(holders=holders(pkg)),
            )]
            added.append(lid)
        still = [lid for lid in uncovered if lid not in added]
        if still or unknown or not texts:
            if still:
                reason = "no text for " + ", ".join(still)
            elif unknown:
                # NOT "harmless, it is only one branch of a choice": an id
                # reaches here only when the expression's value depends on it.
                reason = (
                    "this generator has no fingerprint for "
                    + ", ".join(unknown)
                    + ", and whether the notice requirement is met depends on it"
                )
            else:
                reason = "no notice file at all"
            unresolved.append({
                "name": pkg["name"], "version": pkg["version"], "license": spdx,
                "repository": pkg.get("repository") or "",
                "reason": reason,
            })
        crates.append({
            "name": pkg["name"],
            "version": pkg["version"],
            "license": spdx,
            "repository": pkg.get("repository") or "",
            "build_only": kinds.get(pid, set()) == {"build"},
            "texts": texts,
            "added": added,
            "unknown": unknown,
        })
    crates.sort(key=lambda c: (c["name"], c["version"]))
    return crates, unresolved


def render(crates, unresolved):
    groups = {}
    for crate in crates:
        if not crate["texts"]:
            continue
        key = hashlib.sha256(
            "\n<<<>>>\n".join(f"{n}\n{t}" for n, t in crate["texts"]).encode("utf-8")
        ).hexdigest()
        groups.setdefault(key, {"texts": crate["texts"], "crates": []})["crates"].append(crate)
    ordered = sorted(groups.values(), key=lambda g: g["crates"][0]["name"])

    out = []
    w = out.append
    w("# Third-party notices\n")
    w("<!-- GENERATED FILE - do not edit by hand. Regenerate with")
    w("     `tools/scripts/gen_third_party_notices.sh`; `tests/attribution.rs` fails when a")
    w("     crate in Cargo.lock is missing from it. -->\n")
    w("`gxtb-rs` is distributed under GPL-3.0-or-later (see `LICENSE`). The command")
    w("line binary and the Python extension module STATICALLY LINK the Rust crates")
    w("listed below, so every published artifact is a copy of a substantial portion of")
    w("them. Their licences -- MIT, Apache-2.0, BSD, MPL and others -- require that")
    w("their copyright and permission notices travel with such a copy, so those")
    w("notices are reproduced here in full, and this file ships in both the wheel and")
    w("the sdist.\n")
    w("Scope, stated so it is not mistaken for more than it is:\n")
    w("- This covers the RUST DEPENDENCY CLOSURE: the packages `cargo` resolves from")
    w("  this crate over normal and build edges with ALL features enabled, for every")
    w("  target. That is a superset of what any one published artifact links (a Linux")
    w("  wheel contains no `windows-*` crate), which is the safe direction to err in.")
    w("- Crates reached only through `dev-dependencies` are NOT distributed and are")
    w("  not listed. This crate declares none, so the list is exactly `Cargo.lock`")
    w("  minus the root package.")
    w("- Build-time-only crates (proc macros, build scripts) ARE listed and marked as")
    w("  such. Their own code is not linked, only their output is; reproducing their")
    w("  notices costs nothing, and deciding the question crate by crate does not.")
    w("- A crate that ships no file for a licence its manifest DECLARES gets the")
    w("  canonical text of that licence, with its manifest authors as the copyright")
    w("  holders, labelled as canonical. `faer` is why this case exists: it declares")
    w("  MIT and ships no MIT file, but does ship the notices of the upstreams it")
    w("  vendors (Eigen, LAPACK, SuiteSparse), which are reproduced here as well.")
    w("- DATA provenance is separate from the Rust dependency closure. Baseline and")
    w("  solvation parameter sources and terms are documented in `PARAMETER_NOTICES.md`.")
    w("  `data/parameters/provenance.json` covers the baseline arrays; the solvation")
    w("  review is in `docs/license-and-code-provenance-review.md`. Other data retain")
    w("  their separate notices.\n")
    w("## q-vSZP effective core potentials\n")
    w("The ionic attachment operator uses the unmodified effective core data from the Grimme group's "
      "qvSZP distribution, commit `f4c55d0aa8549bbb5afc7c264c3914f09ca223f7`, under GPLv3. "
      "The original license accompanies the data in `data/ionic_core/qvszp/LICENSE`. The element-resolved "
      "source record describes the independently generated additional semicore orbitals. "
      "[qvSZP source](https://github.com/grimme-lab/qvSZP/tree/f4c55d0aa8549bbb5afc7c264c3914f09ca223f7) "
      "and [provenance record](data/ionic_core/README.md).\n")
    w("The optional atomic spin-orbit calculation embeds coefficients from the Stuttgart potentials "
      "as distributed in PySCF 2.15.1, copyright the PySCF developers, under Apache-2.0. The data record "
      "identifies the exact upstream tables, hashes, and original papers. "
      "[Data provenance](data/ionic_core/README.md#two-component-atomic-potentials) and "
      "[Apache-2.0 text](third_party/licenses/axtb-0.2.0/APACHE-2.0.txt).\n")
    w("## multicharge\n")
    w("The EEQ-BC charge model in `src/formula/eeqbc.rs` is a modified version of code from multicharge, "
      "copyright 2021-2026 Sebastian Ehlert, under Apache-2.0. The changes are listed in that file, and the "
      "related parameter tables in `PARAMETER_NOTICES.md`. "
      "[multicharge source](https://github.com/grimme-lab/multicharge) and "
      "[Apache-2.0 text](third_party/licenses/multicharge-0.6.0/LICENSE).\n")
    w("## Data that NN-xTB models are trained on\n")
    w("This repository contains no training data. The scripts in `tools/scripts` fetch it from the")
    w("authors' deposits, and a model trained on it is a result computed from it. These sources ask")
    w("for attribution; the full list, with versions, licences and what was selected, is in")
    w("[docs/nn-xtb.md](docs/nn-xtb.md#base-121-sources-none-of-them-is-distributed-with-gxtb-rs).\n")
    w("- **RDB7**, version 1.0.1: K. Spiekermann, L. Pattanaik, W. H. Green, "
      "[doi:10.5281/zenodo.6618262](https://doi.org/10.5281/zenodo.6618262), "
      "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A selection of the reactions is used, "
      "converted to another format.")
    w("- **MSR-ACC/TAE25**, version 3: S. Ehlert et al., "
      "[doi:10.5281/zenodo.17629321](https://doi.org/10.5281/zenodo.17629321), "
      "[CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/). A selection of the molecules is used, "
      "converted to another format.")
    w("- **GMTKN55**: L. Goerigk et al., "
      "[doi:10.1039/C7CP04913G](https://doi.org/10.1039/C7CP04913G), "
      "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to another format.\n")
    build_only = sum(1 for c in crates if c["build_only"])
    added = sum(1 for c in crates if c["added"])
    w(f"Crates: **{len(crates)}** ({build_only} build-time only; {added} with canonical")
    w("text supplied for a licence the tarball does not carry).\n")
    w("## Index\n")
    w("| Crate | Version | SPDX | Build-time only | Notice source |")
    w("|---|---|---|---|---|")
    for crate in crates:
        if not crate["texts"]:
            source = "**none - see Unresolved**"
        else:
            source = ", ".join(
                "canonical text" if name.endswith("file)") else f"`{name}`"
                for name, _text in crate["texts"]
            )
        w(f"| `{crate['name']}` | {crate['version']} | "
          f"{crate['license'] or '(none declared)'} | "
          f"{'yes' if crate['build_only'] else ''} | {source} |")
    w("")
    w("## Licence texts\n")
    for group in ordered:
        names = ", ".join(f"`{c['name']} {c['version']}`" for c in group["crates"])
        w(f"### {names}\n")
        spdx = sorted({c["license"] for c in group["crates"] if c["license"]})
        if spdx:
            w(f"SPDX: {', '.join(spdx)}\n")
        for repo in sorted({c["repository"] for c in group["crates"] if c["repository"]}):
            w(f"Upstream: {repo}\n")
        for name, text in group["texts"]:
            w(f"<details><summary>{name}</summary>\n")
            w("```")
            w(text)
            w("```")
            w("</details>\n")
    if unresolved:
        w("## Unresolved\n")
        w("A licence these crates declare is not carried by any text above, and this")
        w("generator has no canonical text for it. Each needs a decision before the")
        w("next release.\n")
        for item in unresolved:
            w(f"- `{item['name']} {item['version']}` - SPDX "
              f"`{item['license'] or 'none declared'}` - {item['reason']}"
              + (f" - {item['repository']}" if item["repository"] else ""))
        w("")
    return "\n".join(out) + "\n"


def self_test():
    """The coverage decision, on inputs that cannot drift with the registry.

    Run as `python3 tools/scripts/gen_third_party_notices.py --self-test`. These are
    the two shapes that used to be judged wrong, plus the wrapping the
    fingerprints depend on.
    """
    apache_stub = [("LICENSE-APACHE", "Licensed under the Apache License, Version 2.0.")]
    apache_real = [("LICENSE-APACHE", "each Contributor hereby grants to You a perpetual,\n"
                                      "worldwide, non-exclusive, no-charge, royalty-free,\n"
                                      "irrevocable copyright license to reproduce")]
    mit_real = [("LICENSE-MIT", "Permission is hereby granted, free of charge, to any person")]
    checks = [
        # A stub that only NAMES Apache-2.0 does not carry it ...
        (covered("Apache-2.0", apache_stub) is False, "apache stub must not count"),
        # ... while the real, line-wrapped grant does.
        (covered("Apache-2.0", apache_real) is True, "wrapped apache grant must count"),
        # A conjunct is not satisfied by the other side of a choice.
        (gaps("(MIT OR Apache-2.0) AND Unicode-3.0", mit_real) == (["Unicode-3.0"], []),
         "AND conjunct must be required"),
        (gaps("MIT OR Apache-2.0", mit_real) == ([], []), "OR must be satisfied by one branch"),
        # WITH is an AND, and its exception is checked rather than waved past.
        (gaps("Apache-2.0 WITH LLVM-exception", apache_real) == (["LLVM-exception"], []),
         "WITH exception must be required"),
        (gaps("MIT AND Nonesuch-1.0", mit_real) == ([], ["Nonesuch-1.0"]),
         "an undecidable conjunct must be surfaced"),
        (gaps("MIT OR Nonesuch-1.0", mit_real) == ([], []),
         "an undecidable ALTERNATIVE of a satisfied choice is harmless"),
        # The `r-efi` shape: no file at all, one judgeable branch. The choice
        # is discharged by supplying that branch, NOT by giving up on the
        # unfingerprintable one.
        (gaps("MIT OR Apache-2.0 OR Nonesuch-1.0", []) == (["MIT"], []),
         "a judgeable branch must be preferred to an undecidable one"),
        (gaps("Nonesuch-1.0 OR Other-2.0", []) == ([], ["Nonesuch-1.0", "Other-2.0"]),
         "a wholly undecidable choice must be surfaced"),
    ]
    failures = [message for ok, message in checks if not ok]
    for message in failures:
        print("SELF-TEST FAIL:", message)
    print(f"self-test: {len(checks) - len(failures)}/{len(checks)} checks passed")
    return 1 if failures else 0


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        raise SystemExit(self_test())
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, output = sys.argv[1], sys.argv[2]
    crates, unresolved = collect(root)
    with io.open(output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render(crates, unresolved))
    added = sum(1 for c in crates if c["added"])
    print(f"wrote {output}: {len(crates)} crates, {added} with canonical text, "
          f"{len(unresolved)} unresolved")
    for item in unresolved:
        print("  UNRESOLVED:", item["name"], item["version"], item["license"],
              "|", item["reason"])
    unknown = sorted({lid for c in crates for lid in c["unknown"]})
    if unknown:
        # These are NOT "choices only, so no notice is missing" -- that line
        # used to be printed unconditionally and was never checked. An id
        # reaches this list only when the expression's value depends on it,
        # which is why the crates carrying them are Unresolved above.
        print("  licence ids this generator cannot fingerprint, and whose coverage "
              "the answer DEPENDS on: " + ", ".join(unknown))


if __name__ == "__main__":
    main()
