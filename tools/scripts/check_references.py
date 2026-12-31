#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Compare the README references with the records registered for their DOIs.

For every DOI the author initials and family names, the volume and the year
written before it must agree with Crossref. Needs network access, so it is run
by hand before a release and is not part of the test suite.
"""

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# A family name is not followed by a period; an abbreviated journal is.
NAME = re.compile(r"((?:[A-Z]\.[ -]?)+) ?((?:van |de |von )?[^\W\d_][\w'’-]*(?: Larsen)?)(?![\w.])")
DOI = re.compile(r"DOI:\s*(10\.\S+?)(?=[;,]?\s|$)")


def plain(text):
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def initials(given):
    return [plain(part)[0] for part in re.split(r"[\s.\-‐]+", given) if part]


def record(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply:
                return json.load(reply)["message"]
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def compare(doi, text):
    """The disagreements between one written reference and its record."""
    try:
        work = record(doi)
    except urllib.error.HTTPError as error:
        return [f"no record ({error.code})"]
    # Titles are in italics and can look like names; leave them out.
    written = NAME.findall(re.sub(r"\*[^*]+\*", " ", text.replace("**", "")))
    authors = [a for a in work.get("author", []) if "family" in a]
    problems = []
    if not written:
        return ["no author is written"]
    if "et al." not in text and len(written) != len(authors):
        problems.append(f"{len(written)} authors written, {len(authors)} registered")
    for (given, family), author in zip(written, authors):
        same_family = plain(family) in plain(author["family"])
        have, want = initials(given), initials(author.get("given", ""))
        # A record can hold fewer initials than the paper, never different ones.
        shared = min(len(have), len(want))
        if not same_family or have[:shared] != want[:shared]:
            problems.append(f"{given}{family} is registered as "
                            f"{author.get('given', '')} {author['family']}")
    volume = work.get("volume")
    if volume and not re.search(rf"\*\*{re.escape(volume)}\*\*", text):
        problems.append(f"volume {volume} is not written")
    years = {str(work[k]["date-parts"][0][0])
             for k in ("published-print", "published-online", "issued") if k in work}
    if not any(year in text for year in years):
        problems.append(f"year {sorted(years)} is not written")
    return problems


def main():
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## References\n", 1)[1].split("\n## ", 1)[0]
    failed = 0
    checked = 0
    for entry in re.split(r"\n- ", section)[1:]:
        entry = " ".join(entry.split())
        start = 0
        dois = list(DOI.finditer(entry))
        if not dois:
            print(f"SKIP {entry[:60]}: no DOI")
        for match in dois:
            text = entry[start:match.start()]
            text = text.split(": ", 1)[-1] if start == 0 else text
            start = match.end()
            problems = compare(match.group(1), text)
            checked += 1
            failed += bool(problems)
            print("FAIL" if problems else "ok  ", match.group(1), "; ".join(problems))
    print(f"{checked} references checked, {failed} disagree")
    return 1 if failed or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
