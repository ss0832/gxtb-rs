#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Run seven crystal systems from retained AFLOW CIFs and inspect geometry.

Reference symmetry identifies the starting phase. Unconstrained optimization
may lower that symmetry; numerical convergence does not establish phase
stability. Distance/volume flags are diagnostics, not a parameter refit.
"""
import argparse
import ast
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from validate_properties import ROOT

SYSTEMS = {
    "cubic": "AB_cF8_225_a_b-001",
    "tetragonal": "A2B_tP6_136_f_a-001",
    "orthorhombic": "A_oC8_64_f-002",
    "hexagonal": "A_hP4_194_bc-001",
    "trigonal": "A_hR2_166_c-001",
    "monoclinic": "A2B_mP12_14_2e_e-001",
    "triclinic": "A2B_aP6_2_2i_i-001",
}


def expression(node, values):
    if isinstance(node, ast.Expression): return expression(node.body, values)
    if isinstance(node, ast.Name) and node.id in values: return values[node.id]
    if isinstance(node, ast.Constant) and isinstance(node.value, (float, int)): return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub): return -expression(node.operand, values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd): return expression(node.operand, values)
    if isinstance(node, ast.BinOp):
        a, b = expression(node.left, values), expression(node.right, values)
        if isinstance(node.op, ast.Add): return a + b
        if isinstance(node.op, ast.Sub): return a - b
        if isinstance(node.op, ast.Div): return a / b
    raise ValueError("unsupported CIF coordinate arithmetic")


def lattice(a, b, c, alpha, beta, gamma):
    alpha, beta, gamma = map(math.radians, (alpha, beta, gamma))
    x = c * math.cos(beta)
    y = c * (math.cos(alpha)-math.cos(beta)*math.cos(gamma)) / math.sin(gamma)
    return [[a,0,0], [b*math.cos(gamma),b*math.sin(gamma),0],
            [x,y,math.sqrt(c*c-x*x-y*y)]]


def dot(a, b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def cartesian(f, rows): return [sum(f[i]*rows[i][axis] for i in range(3)) for axis in range(3)]
def fractional(p, rows):
    volume = dot(rows[0],cross(rows[1],rows[2]))
    return [dot(p,cross(rows[(i+1)%3],rows[(i+2)%3]))/volume for i in range(3)]


def canonical_fraction(value):
    value %= 1.0
    # CIFs print special thirds as 0.33333: restore the exact special
    # fraction before symmetry expansion, otherwise one site becomes three
    # nearly coincident nuclei. Retain general Wyckoff parameters unchanged.
    for denominator in range(1,13):
        exact = round(value*denominator)/denominator
        if abs(value-exact)<5.0e-6: return exact%1.0
    return value


def cif_geometry(path, primitive_rhombohedral=False):
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    scalars, loops = {}, []
    i = 0
    while i < len(lines):
        if lines[i] == "loop_":
            i += 1; names = []
            while i < len(lines) and lines[i].startswith("_"):
                names.append(lines[i]); i += 1
            data = []
            while i < len(lines) and not lines[i].startswith(("_", "loop_", "data_")):
                data.append(shlex.split(lines[i])); i += 1
            loops.append((names,data))
        else:
            fields = shlex.split(lines[i])
            if lines[i].startswith("_"): scalars[fields[0]] = fields[1]
            i += 1
    rows = lattice(*(float(scalars["_cell_length_"+s]) for s in "abc"),
                   *(float(scalars["_cell_angle_"+s]) for s in ["alpha","beta","gamma"]))
    symmetries = ["x,y,z"]
    sites = []
    for names, data in loops:
        if "_symmetry_equiv_pos_as_xyz" in names:
            symmetries = [row[names.index("_symmetry_equiv_pos_as_xyz")] for row in data]
        if "_atom_site_fract_x" in names:
            for row in data:
                sites.append((row[names.index("_atom_site_type_symbol")],
                              [canonical_fraction(float(row[names.index("_atom_site_fract_"+s)])) for s in "xyz"],
                              int(row[names.index("_atom_site_symmetry_multiplicity")])))
    atoms = {}
    for element, position, multiplicity in sites:
        expanded = {}
        for operation in symmetries:
            values = dict(zip("xyz", position))
            f = [canonical_fraction(expression(ast.parse(part,mode="eval"),values)) for part in operation.split(",")]
            key = (element,*(round(x%1,9) for x in f))
            expanded[key] = (element,cartesian(f,rows))
        if len(expanded)!=multiplicity:
            raise ValueError(f"{path}: CIF site expansion {len(expanded)} differs from declared multiplicity {multiplicity}")
        atoms.update(expanded)
    if primitive_rhombohedral:
        a, c = float(scalars["_cell_length_a"]),float(scalars["_cell_length_c"])
        # Obverse R centering: (2/3,1/3,1/3), matching this CIF's operators.
        rows = [[a/2,a/(2*math.sqrt(3)),c/3],[-a/2,a/(2*math.sqrt(3)),c/3],[0,-a/math.sqrt(3),c/3]]
        converted = {}
        for element,p in atoms.values():
            f = [canonical_fraction(x) for x in fractional(p,rows)]
            converted[(element,*(round(x,8) for x in f))] = (element,cartesian(f,rows))
        atoms = converted
    return rows,list(atoms.values()),scalars


def xyz(rows, atoms, comment=""):
    return (f'{len(atoms)}\nLattice="'+" ".join(f"{x:.12f}" for row in rows for x in row)
            +'" pbc="T T T" '+comment+'\n'
            +"".join(element+" "+" ".join(f"{x:.12f}" for x in p)+"\n" for element,p in atoms))


def read_xyz(path):
    lines = path.read_text().splitlines()
    numbers = list(map(float,re.search(r'Lattice="([^"]+)"',lines[1]).group(1).split()))
    rows = [numbers[i:i+3] for i in range(0,9,3)]
    atoms = [(fields[0],list(map(float,fields[1:4]))) for fields in
             (line.split() for line in lines[2:2+int(lines[0])])]
    return rows,atoms,lines[1]


def metrics(rows, atoms):
    volume = dot(rows[0],cross(rows[1],rows[2]))
    lengths = [math.sqrt(dot(row,row)) for row in rows]
    angles = [math.degrees(math.acos(max(-1,min(1,dot(rows[i],rows[j])/(lengths[i]*lengths[j])))))
              for i,j in [(1,2),(0,2),(0,1)]]
    # Positions are wrapped before a conservative image search; perpendicular
    # widths set a rigorous range for all pairs within the shortest row length.
    positions = [cartesian([x%1 for x in fractional(p,rows)],rows) for _,p in atoms]
    reach = min(lengths)
    widths = [volume/math.sqrt(dot(cross(rows[(i+1)%3],rows[(i+2)%3]),
                                  cross(rows[(i+1)%3],rows[(i+2)%3]))) for i in range(3)]
    bounds = [int(reach/h)+1 for h in widths]
    if math.prod(2*b+1 for b in bounds)>1000000: raise ValueError("collapsed cell in geometry audit")
    translations = [(n,cartesian(n,rows)) for n in itertools.product(*(range(-b,b+1) for b in bounds))]
    shortest = math.inf; pair = None; nearest = []
    for i,p in enumerate(positions):
        closest = math.inf
        for j,q in enumerate(positions):
            for n,t in translations:
                if i==j and n==(0,0,0): continue
                d = math.sqrt(sum((p[a]-q[a]+t[a])**2 for a in range(3)))
                closest = min(closest,d)
                if d<shortest: shortest,pair=d,[i+1,j+1,list(n)]
        nearest.append(closest)
    return {"volume_a3":volume,"lengths_a":lengths,"angles_deg":angles,
            "minimum_distance_a":shortest,"closest_pair":pair,"nearest_distances_a":nearest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--iterations",type=int,default=80)
    parser.add_argument("--timeout",type=int,default=1800)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--filter",default="")
    args = parser.parse_args(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    inputs=out/"inputs"; inputs.mkdir(exist_ok=True)
    binary_hash=hashlib.sha256(args.binary.read_bytes()).hexdigest()
    snapshot=out/("gxtb-rs-"+binary_hash)
    if not snapshot.exists(): snapshot.write_bytes(args.binary.read_bytes()); snapshot.chmod(0o755)
    initial={}; jobs=[]
    for system,prototype in SYSTEMS.items():
        rows,atoms,scalars=cif_geometry(out/"references"/(prototype+".cif"),system=="trigonal")
        reference=metrics(rows,atoms)
        initial[system]={"prototype":prototype,"space_group":scalars.get("_symmetry_Int_Tables_Number"),
                         "source":"https://aflow.org/p/"+prototype+"/", "reference":reference,"atoms":len(atoms)}
        # A small stretch/displacement probes actual motion, not just a
        # symmetry-stationary zero-force point. Preserve a separate reference.
        (inputs/(system+"_reference.xyz")).write_text(xyz(rows,atoms))
        rows=[[1.01*x for x in row] for row in rows]
        atoms=[(element,[1.01*x for x in p]) for element,p in atoms]
        atoms[0][1][0]+=0.02
        (inputs/(system+".xyz")).write_text(xyz(rows,atoms,"perturbed AFLOW reference"))
        for stage,flags in [("fixed",["--opt"]),("cell",["--cell-opt"])]:
            name=system+"_"+stage
            if args.filter and args.filter not in name: continue
            command=[str(snapshot),str(inputs/(system+".xyz")),*flags,
                     "--opt-max-iterations",str(args.iterations),"--opt-output",str(out/(name+".xyz")),
                     "--opt-traj",str(out/(name+".traj.xyz")),"--params",str(ROOT/"data/parameters")]
            jobs.append((name,system,command))
    (out/"reference-metadata.json").write_text(json.dumps(initial,indent=2)+"\n")
    def run(job):
        name,system,command=job; log=out/(name+".log"); record=out/(name+".json")
        if record.exists():
            previous=json.loads(record.read_text())
            if previous.get("command")==command and previous.get("status")!="timeout": return previous
        start=time.monotonic()
        with log.open("w") as stream:
            try:
                finished=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,
                    env={**os.environ,"RAYON_NUM_THREADS":"2"},timeout=args.timeout)
                status="returned" if finished.returncode==0 else "failed"
            except subprocess.TimeoutExpired: status="timeout"
        content=log.read_text(errors="replace")
        result={"case":name,"system":system,"command":command,"binary_sha256":binary_hash,
                "elapsed_seconds":time.monotonic()-start,"status":status,
                "converged":bool(re.search(r'optimization: converged=true',content)),
                "reference":initial[system]}
        destination=out/(name+".xyz")
        if destination.exists() and status=="returned":
            rows,atoms,comment=read_xyz(destination); final=metrics(rows,atoms)
            result["final"]=final
            result["volume_ratio"]=final["volume_a3"]/initial[system]["reference"]["volume_a3"]
            result["nearest_distance_ratio"]=final["minimum_distance_a"]/initial[system]["reference"]["minimum_distance_a"]
            result["geometry_flags"]=[label for label,condition in [
                ("near-coincident nuclei",final["minimum_distance_a"]<0.7),
                ("large volume departure",not 0.7<result["volume_ratio"]<1.3),
                ("large nearest-neighbor departure",not 0.7<result["nearest_distance_ratio"]<1.3),
                ("extreme cell angle",min(final["angles_deg"])<30 or max(final["angles_deg"])>150)] if condition]
            result["termination"]=[line for line in content.splitlines() if "optimization" in line and ("converged=" in line or "termination:" in line)]
        result["error_tail"]=content.splitlines()[-3:] if status!="returned" else []
        record.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result),flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(run,jobs))
    (out/"crystal-system-summary.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__": main()
