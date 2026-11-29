#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Compare retained optimized structures with their reference local shells.

Distances include periodic images. Inversion is tested modulo a global origin;
first-shell departures do not by themselves distinguish sampling from model
error. This is a geometry audit, not an energetic stability certificate.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
from validate_crystal_systems import cartesian, fractional, read_xyz, dot, cross


def shells(rows, atoms):
    volume = abs(dot(rows[0],cross(rows[1],rows[2])))
    widths = [volume/math.sqrt(dot(cross(rows[(i+1)%3],rows[(i+2)%3]),cross(rows[(i+1)%3],rows[(i+2)%3]))) for i in range(3)]
    reach = min(math.sqrt(dot(row,row)) for row in rows)*1.5
    bounds = [math.ceil(reach/w)+1 for w in widths]
    if math.prod(2*b+1 for b in bounds)>1000000: raise ValueError("image limit in geometry audit")
    images = [(n,cartesian(n,rows)) for n in itertools.product(*(range(-b,b+1) for b in bounds))]
    positions = [cartesian([f%1 for f in fractional(p,rows)],rows) for _,p in atoms]
    result=[]
    for i,p in enumerate(positions):
        neighbors=[]
        for j,q in enumerate(positions):
            for n,t in images:
                if i==j and n==(0,0,0): continue
                d=math.sqrt(sum((q[a]+t[a]-p[a])**2 for a in range(3)))
                if d<reach: neighbors.append((d,atoms[j][0]))
        neighbors.sort()
        result.append(neighbors[:24])
    return result


def inversion_residual(rows,atoms):
    fractions=[fractional(p,rows) for _,p in atoms]
    # An inversion maps site 0 into a site of the same species; enumerate
    # these possible origins and require a bijection of all species.
    best=math.inf
    for j in range(len(atoms)):
        if atoms[0][0]!=atoms[j][0]: continue
        shift=[fractions[0][a]+fractions[j][a] for a in range(3)]
        candidates=[]
        for i,f in enumerate(fractions):
            target=[shift[a]-f[a] for a in range(3)]
            row=[]
            for k,g in enumerate(fractions):
                if atoms[i][0]!=atoms[k][0]: continue
                d=[g[a]-target[a] for a in range(3)]
                centre=[round(x) for x in d]
                error=min(math.sqrt(dot(v,v)) for n in itertools.product((-1,0,1),repeat=3)
                          for v in [cartesian([d[a]-centre[a]-n[a] for a in range(3)],rows)])
                row.append((error,k))
            candidates.append(sorted(row))
        # Exact assignment by subset DP (at most 12 sites in this cohort).
        costs={0:0.0}
        for row in candidates:
            next_costs={}
            for mask,cost in costs.items():
                for error,k in row:
                    if mask & (1<<k): continue
                    key=mask|(1<<k)
                    next_costs[key]=min(next_costs.get(key,math.inf),max(cost,error))
            costs=next_costs
        best=min(best,costs.get((1<<len(atoms))-1,math.inf))
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args(); results=[]
    for path in sorted(args.directory.glob("*.json")):
        record=json.loads(path.read_text())
        if not isinstance(record,dict) or "case" not in record: continue
        reference=args.directory/"inputs"/(record["system"]+"_reference.xyz")
        final=args.directory/(record["case"]+".xyz")
        if not final.exists(): continue
        refrows,refatoms,_=read_xyz(reference); rows,atoms,_=read_xyz(final)
        first=shells(refrows,refatoms); last=shells(rows,atoms)
        comparison=[]
        for i,(a,b) in enumerate(zip(first,last)):
            cutoff=a[0][0]*1.15
            initial=[x for x in a if x[0]<cutoff]; current=[x for x in b if x[0]<cutoff]
            comparison.append({"atom":i+1,"species":atoms[i][0],"reference_shell_count":len(initial),
                "final_shell_count":len(current),"reference_nearest_a":a[0][0],"final_nearest_a":b[0][0],
                "first_shell_species_preserved":sorted(x[1] for x in initial)==sorted(x[1] for x in current)})
        residual=inversion_residual(rows,atoms)
        flags=list(record.get("geometry_flags",[]))
        if residual>0.02: flags.append("inversion departure exceeds 0.02 Angstrom")
        if any(not x["first_shell_species_preserved"] for x in comparison): flags.append("reference first-shell coordination changed")
        if any(abs(x["final_nearest_a"]/x["reference_nearest_a"]-1)>0.1 for x in comparison): flags.append("nearest distance changed by over 10 percent")
        results.append({"case":record["case"],"binary_sha256":record["binary_sha256"],"status":record["status"],
            "converged":record["converged"],"inversion_residual_a":residual,"geometry_flags":flags,"shells":comparison})
    (args.directory/"geometry-audit.json").write_text(json.dumps(results,indent=2)+"\n")
    for result in results: print(result["case"],result["converged"],result["geometry_flags"])


if __name__=="__main__": main()
