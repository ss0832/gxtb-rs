#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Fetch the NIST CCCBDB pages the NN-xTB corpus reads (raw HTML only).

NIST Computational Chemistry Comparison and Benchmark Database (CCCBDB),
Standard Reference Database 101, release 22 (May 2022),
<https://cccbdb.nist.gov/>. US-government factual data; NOT distributed with
gxtb-rs (docs/nn-xtb.md §12 lists the source).

What is fetched, following the gfn2-rs NN-xTB corpus (its
THIRD_PARTY_NOTICES.md §4):

* the calculated harmonic-frequency cohorts: for every NEUTRAL,
  non-isotopologue species with a completed calculation at
  CCSD(T)/cc-pVTZ (`method=12&basis=6`) or B3LYP/6-31G* (`method=8&basis=1`),
  the frequency page `vibs3x.asp?casno=<CAS>&method=M&basis=B` and the
  same-level calculated geometry `geom3x.asp?method=M&basis=B` (the site
  serves the geometry of the species the preceding frequency request
  selected; the two pages' species headers are checked to agree);
* the experimental dipole list `diplistx.asp` (one page).

gfn2-rs kept 292 + 412 of these after dropping imaginary modes and
mode-count/linearity inconsistencies; it did not publish the species list,
so this fetches the whole population the same rules select from, and the
conversion step (`prepare_nn_corpus.py`) applies the rules.

Politeness: one request at a time, `--spacing` seconds apart (default 15 s:
a first run at 2 s received HTTP 429 after 26 pages), a descriptive
User-Agent, robots.txt respected (it disallows only `/requestmost2.asp`). An
HTTP 429 is obeyed, not worked around: the run waits `Retry-After` (10 min when
absent), doubles its spacing (at most 60 s) and continues; a third 429 in a row
stops it. A network failure (read timeout, reset connection) is retried after
60 s times the number of consecutive failures; a fifth in a row stops the run.
The run STOPS on any other non-200 status, on a bot-challenge page,
or on a round loss it cannot restore with one plain form post. Resumable:
pages already on disk are skipped.
"""
import argparse
import hashlib
import html
import http.client
import http.cookiejar
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://cccbdb.nist.gov/"
USER_AGENT = "gxtb-rs NN corpus fetch (research use; rate-limited, honours 429)"
LEVELS = {"ccsdt_cc-pvtz": (12, 6), "b3lyp_6-31gs": (8, 1)}


class Stop(Exception):
    pass


class Client:
    def __init__(self, spacing):
        self.spacing = spacing
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.last = 0.0
        self.throttled = 0
        self.failures = 0

    def request(self, path, data=None, referer=None):
        while True:
            wait = self.spacing - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            headers = {"User-Agent": USER_AGENT}
            if referer:
                headers["Referer"] = BASE + referer
            body = urllib.parse.urlencode(data).encode() if data else None
            request = urllib.request.Request(BASE + path, data=body, headers=headers)
            try:
                with self.opener.open(request, timeout=60) as response:
                    status = response.status
                    final = response.geturl()
                    text = response.read().decode("latin-1")
            except urllib.error.HTTPError as error:
                self.last = time.time()
                if error.code != 429:
                    raise Stop(f"{path}: HTTP {error.code}") from error
                self.throttled += 1
                if self.throttled >= 3:
                    raise Stop(f"{path}: HTTP 429 three times in a row; stopping") from error
                retry = error.headers.get("Retry-After", "")
                pause = int(retry) if retry.isdigit() else 600
                self.spacing = min(2.0 * self.spacing, 60.0)
                print(f"  HTTP 429 on {path}: waiting {pause} s, spacing now {self.spacing:.0f} s",
                      flush=True)
                time.sleep(pause)
                continue
            except (TimeoutError, ConnectionError, urllib.error.URLError,
                    http.client.HTTPException) as error:
                self.last = time.time()
                self.failures += 1
                if self.failures >= 5:
                    raise Stop(f"{path}: {self.failures} network failures in a row ({error}); "
                               "stopping") from error
                pause = 60 * self.failures
                print(f"  network failure on {path} ({error}); waiting {pause} s", flush=True)
                time.sleep(pause)
                continue
            self.last = time.time()
            self.throttled = 0
            self.failures = 0
            break
        if status != 200:
            raise Stop(f"{path}: HTTP {status}")
        lowered = text.lower()
        if "just a moment" in lowered or "cf-chl" in lowered or "challenge-form" in lowered:
            raise Stop(f"{path}: a bot-challenge page was served; stopping (never bypassed)")
        return final, text

    def open_session(self):
        self.request("")
        self.request("vibs1x.asp")
        self.request("getformx.asp", {"formula": "H2O", "submit1": "Submit"}, "vibs1x.asp")


def plain(fragment):
    """Tag-free text with every whitespace run (the `&nbsp;` the site mixes
    into species names included) collapsed to one space."""
    text = html.unescape(re.sub(r"<[^>]+>", "", fragment))
    return re.sub(r"[\s ]+", " ", text).strip()


def species_table(listing):
    """(formula, name) -> list of (casno, charge, atoms) from listallnumx.asp."""
    table = {}
    for row in re.findall(r"<tr>(.*?)</tr>", listing, re.I | re.S):
        link = re.search(r"alldata2x\.asp\?casno=(\d+)&charge=(-?\d+)", row)
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.I | re.S)
        if not link or len(cells) < 3:
            continue
        key = (plain(cells[1]), plain(cells[2]))
        atoms = int(plain(cells[3])) if len(cells) > 3 and plain(cells[3]).isdigit() else 0
        table.setdefault(key, []).append((link.group(1), int(link.group(2)), atoms))
    return table


def completed(done_page):
    """(formula, name, formula_html) rows before the `notdone` marker (the
    page's second table lists the species NOT done at the level)."""
    if 'id="notdone"' not in done_page:
        raise Stop("the calculations-done page has no `notdone` marker; its layout changed")
    head = done_page.split('id="notdone"')[0]
    rows = []
    for row in re.findall(r"<TR>(.*?)</TR>", head, re.I | re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.I | re.S)
        if len(cells) >= 3 and plain(cells[0]).isdigit():
            rows.append((plain(cells[1]), plain(cells[2]), cells[1]))
    return rows


def header(page, label):
    """The species line of a frequency/geometry page, e.g. 'H 2 O (Water)'."""
    text = plain(page)
    match = re.search(label + r" for (.{1,120}?\))", text)
    return match.group(1) if match else None


def corpus_page_root(output):
    """--output is the corpus root, never its raw/cccbdb leaf."""
    output = pathlib.Path(output).resolve()
    if output.name.lower() == "cccbdb" and output.parent.name.lower() == "raw":
        raise ValueError("--output must be the corpus root, not raw/cccbdb; "
                         f"use {output.parent.parent}")
    return output / "raw" / "cccbdb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--spacing", type=float, default=15.0)
    parser.add_argument("--limit", type=int, default=0, help="stop after N species (0 = all)")
    args = parser.parse_args()
    try:
        root = corpus_page_root(args.output)
    except ValueError as error:
        parser.error(str(error))
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"pages": {}}
    client = Client(args.spacing)

    def save(relative, url, text):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("latin-1")
        path.write_bytes(data)
        manifest["pages"][relative] = {
            "url": url,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "accessed": time.strftime("%Y-%m-%d"),
        }
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")

    def cached(relative, path_query, data=None, referer=None):
        path = root / relative
        if path.exists():
            return path.read_bytes().decode("latin-1")
        _, text = client.request(path_query, data, referer)
        save(relative, BASE + path_query, text)
        return text

    try:
        client.open_session()
        listing = cached("lists/listallnumx.html", "listallnumx.asp")
        cached("lists/diplistx.html", "diplistx.asp")
        table = species_table(listing)
        fetched = 0
        for level, (method, basis) in LEVELS.items():
            done = cached(f"lists/calcdone_{method}_{basis}.html",
                          f"calcdone2x.asp?method={method}&basis={basis}")
            chosen = []
            for formula, name, formula_html in completed(done):
                if "<sup>" in formula_html.lower():
                    continue  # an ion
                if re.search(r"(^|[^A-Za-z])D([^a-z]|$)", formula) or "deuter" in name.lower():
                    continue  # an isotopologue
                # Neutral molecules only: an atom has no vibration.
                neutral = [
                    cas
                    for cas, charge, atoms in table.get((formula, name), [])
                    if charge == 0 and atoms > 1
                ]
                if len(neutral) == 1 and neutral[0] not in chosen:
                    chosen.append(neutral[0])
            print(f"{level}: {len(chosen)} neutral non-isotopologue species", flush=True)
            for cas in chosen:
                if args.limit and fetched >= args.limit:
                    raise Stop(f"--limit {args.limit} reached")
                vib_rel = f"{level}/{cas}_vib.html"
                geom_rel = f"{level}/{cas}_geom.html"
                if (root / vib_rel).exists() and (root / geom_rel).exists():
                    continue
                vib_query = f"vibs3x.asp?casno={cas}&method={method}&basis={basis}"
                final, vib = client.request(vib_query)
                if "vibs1x.asp" in final:  # the round expired: restore it once
                    client.open_session()
                    final, vib = client.request(vib_query)
                    if "vibs1x.asp" in final:
                        raise Stop(f"{cas}: session could not be restored")
                _, geom = client.request(f"geom3x.asp?method={method}&basis={basis}")
                a, b = header(vib, "Calculated Frequencies"), header(geom, "Geometry")
                if a is None or b is None or a != b:
                    print(f"  {cas}: species headers disagree ({a!r} vs {b!r}); skipped", flush=True)
                    continue
                save(vib_rel, BASE + vib_query, vib)
                save(geom_rel, BASE + f"geom3x.asp?method={method}&basis={basis} (after {vib_query})", geom)
                fetched += 1
                if fetched % 25 == 0:
                    print(f"  {fetched} species pairs fetched", flush=True)
    except Stop as stop:
        print(f"STOPPED: {stop}", flush=True)
        return 2
    print(f"done: {len(manifest['pages'])} pages in {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
