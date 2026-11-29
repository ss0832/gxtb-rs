# This file is part of gxtb-rs.
"""Transcribe numsa v0.2.0 / CPCM-X tables without fitting any constants."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
ref = root.parent / "reference"
out = root / "data/parameters/solvation/cosmors"
source = (ref / "numsa/src/smd/init.f90").read_text(encoding="utf-8")
descriptors = {}
for names, values in re.findall(r"case\s*\(([^)]+)\)\s*Call init_smd_ot\(param,([^\n]+)\)", source, re.I):
    vals = re.findall(r"([-+\d.]+)_wp", values)
    if len(vals) == 6:
        for name in re.findall(r"'([^']+)'", names):
            descriptors[name] = vals
header = "# numsa v0.2.0, 3145b756c05883cec9698142b436c057546e2ac7; LGPL-3.0-or-later\n"
(out / "smd_descriptors.tsv").write_text(header + "# solvent n alpha beta gamma arom fclbr (last two are squared again by upstream)\n" + "\n".join("\t".join([k, *v]) for k,v in sorted(descriptors.items())) + "\n")
data = (ref / "numsa/src/numsa/data.f90").read_text(encoding="utf-8")
block = data.split("vdw_rad_smd(88) = aatoau * [", 1)[1].split("]", 1)[0]
block = re.sub(r"!.*", "", block).replace("smdstub", "2.000_wp")
radii = re.findall(r"([\d.]+)_wp", block)
assert len(radii) == 88
symbols = "h he li be b c n o f ne na mg al si p s cl ar k ca sc ti v cr mn fe co ni cu zn ga ge as se br kr rb sr y zr nb mo tc ru rh pd ag cd in sn sb te i xe cs ba la ce pr nd pm sm eu gd tb dy ho er tm yb lu hf ta w re os ir pt au hg tl pb bi po at rn fr ra".split()
(out / "smd_radii.tsv").write_text(header + "# element radius/Angstrom; missing radii use upstream's 2.000 stub\n" + "\n".join(f"{s}\t{r}" for s,r in zip(symbols,radii)) + "\n")
for provenance in ("gtb", "xtb"):
    # Preserve the raw parameter sections; their row order defines column order.
    (out / f"smd_{provenance}_other.dat").write_bytes((ref / f"cpcmx/DB/{provenance}/smd_ot").read_bytes())
print(f"Imported {len(descriptors)} solvent descriptors and {len(radii)} radii")
