"""Pose-only atom, residue, and chain-pair physics with explicit unavailable values."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import string
import time

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from sasa import evaluate as sample_exposure, sphere

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
VDW = CONFIG["vdw_radii_angstrom"]
BACKBONE = {"N", "CA", "C", "O", "OXT"}
CANONICAL = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
TERMS = ("fa_atr", "fa_rep", "fa_elec", "fa_sol", "lk_ball_wtd")
ENERGY = TERMS + ("fa_elec_favorable", "fa_elec_unfavorable")
OVERLAP = tuple(f"{x}_{c}" for c in ("bb", "mixed", "ss") for x in ("max_overlap", "overlap_gt04"))
BURIAL = ("delta_sasa", "nonpolar_delta_sasa", "polar_delta_sasa")
HB = ("hbond_donor_count", "hbond_acceptor_count", "hbond_sum", "hbond_best", "hbond_best_distance", "hbond_best_angle")
UNSAT = ("newly_buried", "satisfied_cross", "satisfied_elsewhere_only", "unsatisfied",
         "unsatisfied_charged", "burial_newly_buried", "burial_satisfied_cross",
         "burial_elsewhere_only", "burial_unsatisfied", "burial_unsatisfied_charged")
RESIDUE = ("min_heavy_distance", "opposite_residues_le5", "opposite_residues_le8") + OVERLAP + BURIAL + ENERGY + HB + UNSAT
PAIR = ("min_heavy_distance", "interface_residues_a", "interface_residues_g",
        "sc", "area_a", "area_g", "area_sum", "half_area",
        "nonpolar_a", "nonpolar_g", "polar_a", "polar_g",
        *ENERGY, "qualifying_cross_hbonds", "qualifying_cross_hbond_energy",
        "clashing_fraction_a", "clashing_fraction_g", "rep_mean_a", "rep_mean_g",
        "rep_p90_a", "rep_p90_g", "unsatisfied_fraction_a", "unsatisfied_fraction_g",
        "atr_per_area", "rep_per_area", "elec_per_area",
        "exact_rep_backbone_backbone", "exact_rep_mixed", "exact_rep_side_side")
SITE = ("sasa_full", "sasa_removed", "delta_sasa", "donor", "acceptor", "charge",
        "strongest_cross", "qualifying_cross", "qualifying_same_chain", "qualifying_other_chain",
        "is_newly_buried", "is_apparently_unsatisfied")
BOND = ("energy", "heavy_distance", "dha_angle", "qualifies", "rosetta_allowed")
SC_REASONS = {"available": 0, "empty_interface": 1, "unusable_chemistry": 2, "surface_failed": 3}
POLAR_CARBON = {
    "ARG": {"CZ"}, "ASN": {"CG"}, "ASP": {"CG"}, "GLN": {"CD"}, "GLU": {"CD"},
    "HIS": {"CG", "CD2", "CE1"}, "LYS": {"CE"}, "SER": {"CB"}, "THR": {"CB"},
    "TRP": {"CD1", "CE2"}, "TYR": {"CZ"},
}
CHARGED = {"ARG": (1, {"NH1", "NH2", "NE"}), "LYS": (1, {"NZ"}),
           "ASP": (-1, {"OD1", "OD2"}), "GLU": (-1, {"OE1", "OE2"})}
SURFACE_POINTS = sphere(CONFIG["sasa"]["n-points"])
WORKER = None


@dataclass
class Atoms:
    xy: np.ndarray
    chain: np.ndarray
    residue: np.ndarray
    name: np.ndarray
    element: np.ndarray
    comp: np.ndarray
    res_chain: np.ndarray
    res_pos: np.ndarray
    res_comp: np.ndarray
    chains: tuple[str, ...]


def read_atoms(blob, sequences, chains):
    block = gemmi.cif.read_string(blob.decode()).sole_block()
    table = block.find("_atom_site.", ["label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
                                      "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z"])
    chain_idx = {name: i for i, name in enumerate(chains)}
    residue_idx = {}
    seen = set()
    xyz, c, r, names, elements, comps = [], [], [], [], [], []
    rc, rp, ra = [], [], []
    for row in table:
        chain, pos, aa, name, elem = map(gemmi.cif.as_string, tuple(row)[:5])
        elem = elem.upper()
        if elem in ("H", "D"):
            continue
        key = chain, int(pos)
        if chain not in chain_idx or not 1 <= int(pos) <= len(sequences[chain]) or (*key, name) in seen:
            raise ValueError("Unexpected predicted residue or duplicate atom identity")
        seen.add((*key, name))
        if key not in residue_idx:
            residue_idx[key] = len(rc)
            rc.append(chain_idx[chain])
            rp.append(int(pos))
            ra.append(aa)
        rid = residue_idx[key]
        expected = sequences[chain][int(pos)-1]
        actual = gemmi.find_tabulated_residue(aa).one_letter_code.upper()
        if ra[rid] != aa or (expected in "ACDEFGHIKLMNPQRSTVWY" and actual != expected):
            raise ValueError("CIF amino acid disagrees with frozen input")
        c.append(chain_idx[chain])
        r.append(rid)
        names.append(name)
        elements.append(elem)
        comps.append(aa)
        xyz.append([float(row[i]) for i in (5, 6, 7)])
    if len(residue_idx) != sum(map(len, sequences.values())):
        raise ValueError("CIF does not cover the frozen residue grid")
    xy = np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite CIF coordinate")
    return Atoms(xy, np.asarray(c), np.asarray(r), np.asarray(names), np.asarray(elements), np.asarray(comps),
                 np.asarray(rc), np.asarray(rp), np.asarray(ra), chains)


def pdb_string(atoms):
    # Surrogate IDs preserve original positions, including across omitted residues.
    ids = string.ascii_uppercase + string.ascii_lowercase + string.digits
    records, mapping, omitted = [], {}, []
    segment = -1
    last = None
    for ri, (ch, pos, comp) in enumerate(zip(atoms.res_chain, atoms.res_pos, atoms.res_comp)):
        ix = np.flatnonzero(atoms.residue == ri)
        if comp not in CANONICAL or any(atoms.element[j] not in VDW for j in ix):
            omitted.append(ri)
            continue
        if last != (int(ch), int(pos)-1):
            if records:
                records.append("TER")
            segment += 1
        if segment >= len(ids) or pos > 9999:
            raise ValueError("Too many Rosetta segments or positions for PDB transport")
        key = (ids[segment], int(pos))
        mapping[key] = ri
        last = int(ch), int(pos)
        for j in ix:
            x, y, z = atoms.xy[j]
            if max(map(abs, (x, y, z))) >= 999.999 or len(records) >= 99998:
                raise ValueError("PDB transport coordinate or serial overflow")
            atom = atoms.name[j]
            name = f" {atom:<3}" if len(atom) < 4 and len(atoms.element[j]) == 1 else f"{atom:<4}"
            records.append(f"ATOM  {len(records)+1:5d} {name} {comp:>3} {key[0]}{pos:4d}    "
                           f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atoms.element[j]:>2}")
    return "\n".join([*records, "TER", "END", ""]), mapping, omitted


def init_rosetta():
    global WORKER
    if WORKER is None:
        import pyrosetta
        from pyrosetta import rosetta
        pyrosetta.init(CONFIG["rosetta_options"], silent=True)
        score = pyrosetta.create_score_function(CONFIG["rosetta_weights"])
        WORKER = rosetta, score, tuple(getattr(rosetta.core.scoring, term) for term in TERMS)
    return WORKER


def xyz(v):
    return np.array([v.x, v.y, v.z])


def build_chemistry(atoms, identity):
    r, score, terms = init_rosetta()
    seed = int.from_bytes(hashlib.sha256((CONFIG["version"] + "|" + identity).encode()).digest()[:4], "big")
    r.numeric.random.rg().set_seed(seed % (2**31 - 2) + 1)
    pdb, mapping, omitted = pdb_string(atoms)
    p = r.core.pose.Pose()
    r.core.import_pose.pose_from_pdbstring(p, pdb)
    if not p.size():
        raise ValueError("No usable protein residues for Rosetta")
    pdb_info = p.pdb_info()
    res_to_pose = {}
    for i in range(1, p.size()+1):
        key = (pdb_info.chain(i), pdb_info.number(i))
        ri = mapping[key]
        if ri in res_to_pose:
            raise ValueError("Rosetta residue mapping is not one-to-one")
        res_to_pose[ri] = i
    if len(res_to_pose) != len(mapping):
        raise ValueError("Rosetta omitted a supposedly supported residue")
    r.core.pack.optimizeH(p, score)
    donor = np.zeros(len(atoms.xy), dtype=bool)
    acceptor = donor.copy()
    charge = np.zeros(len(atoms.xy), dtype=np.int8)
    atom_to_pose = {}
    atom_back = {}
    reconstructed, dropped = [], []
    drift = 0.0
    original = {(int(i), str(n)): j for j, (i, n) in enumerate(zip(atoms.residue, atoms.name))}
    for ri, i in res_to_pose.items():
        res = p.residue(i)
        for j in range(1, res.nheavyatoms()+1):
            name = res.atom_name(j).strip()
            if (ri, name) not in original:
                reconstructed.append((ri, name))
                continue
            a = original[ri, name]
            atom_to_pose[a] = i, j
            atom_back[i, j] = a
            drift = max(drift, float(np.linalg.norm(xyz(res.xyz(j))-atoms.xy[a])))
            kind = res.atom_type(j)
            donor[a], acceptor[a] = kind.is_donor(), kind.is_acceptor()
            sign, group = CHARGED.get(atoms.res_comp[ri], (0, set()))
            if name in group:
                charge[a] = sign
            elif name == "N" and res.is_lower_terminus():
                charge[a] = 1
            elif name in ("O", "OXT") and res.is_upper_terminus():
                charge[a] = -1
    for a, ri in enumerate(atoms.residue):
        if ri in res_to_pose and a not in atom_to_pose:
            dropped.append((int(ri), str(atoms.name[a])))
    if drift > CONFIG["heavy_coordinate_tolerance_angstrom"]:
        raise ValueError(f"Supplied heavy atoms moved by {drift:.6g} angstrom")
    score(p)
    hset = r.core.scoring.hbonds.HBondSet()
    r.core.scoring.hbonds.fill_hbond_set(p, False, hset, False, False, False, False)
    bonds = []
    for k in range(1, hset.nhbonds()+1):
        hb = hset.hbond(k)
        ri, ai = hb.don_res(), hb.acc_res()
        h = hb.don_hatm()
        d, a = p.residue(ri).atom_base(h), hb.acc_atm()
        if (ri, d) not in atom_back or (ai, a) not in atom_back:
            continue
        donor_xyz, h_xyz, acc_xyz = xyz(p.residue(ri).xyz(d)), xyz(p.residue(ri).xyz(h)), xyz(p.residue(ai).xyz(a))
        u, v = donor_xyz-h_xyz, acc_xyz-h_xyz
        angle = np.degrees(np.arccos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)), -1, 1)))
        x, y = atom_back[ri, d], atom_back[ai, a]
        donor[x], acceptor[y] = True, True
        energy = hb.energy()
        allowed = bool(hset.allow_hbond(k))
        qualifies = energy <= CONFIG["hbond_qualifying_raw_energy"] and (
            allowed or not CONFIG["hbond_require_rosetta_allowed"]
        )
        bonds.append((x, y, energy, np.linalg.norm(donor_xyz-acc_xyz), angle,
                      qualifies, allowed))
    nonpolar = np.array([((el == "C" and name != "C" and name not in POLAR_CARBON.get(comp, ()))
                         or el in ("S", "SE")) for el, name, comp in zip(atoms.element, atoms.name, atoms.comp)])
    nonpolar &= ~(donor | acceptor)
    return dict(p=p, r=r, score=score, terms=terms, donor=donor, acceptor=acceptor, charge=charge,
                nonpolar=nonpolar, bonds=bonds, atom_to_pose=atom_to_pose, res_to_pose=res_to_pose,
                omitted=omitted, dropped=dropped, reconstructed=reconstructed, drift=drift,
                valid=not omitted and not dropped)


def indexed_atoms(atoms):
    return [np.flatnonzero(atoms.chain == c) for c in range(len(atoms.chains))]


def neighbors(atoms, ia, ig):
    a, g = cKDTree(atoms.xy[ia]), cKDTree(atoms.xy[ig])
    found = a.sparse_distance_matrix(g, CONFIG["geometry_cutoff_angstrom"], output_type="ndarray")
    minimum = float(found["v"].min()) if len(found) else float(a.query(atoms.xy[ig], k=1)[0].min())
    return ia[found["i"]], ig[found["j"]], found["v"], minimum


def sasa(atoms, by_chain, removals):
    radii = np.array([VDW.get(el, np.nan) for el in atoms.element])
    if not np.isfinite(radii).all():
        raise ValueError("SASA radii undefined for a predicted heavy element")
    full, burial = sample_exposure(atoms.xy, radii + CONFIG["sasa"]["probe-radius"],
                                  atoms.chain, len(atoms.chains), SURFACE_POINTS)
    return full, {chain:full + burial[chain] for chain in removals}


def sc_value(chem, sides):
    if not chem["valid"]:
        return np.nan, SC_REASONS["unusable_chemistry"]
    calc = chem["r"].core.scoring.sc.ShapeComplementarityCalculator()
    if not calc.Init():
        return np.nan, SC_REASONS["surface_failed"]
    for side, residues in enumerate(sides):
        for ri in residues:
            calc.AddResidue(side, chem["p"].residue(chem["res_to_pose"][int(ri)]))
    if calc.Calc():
        value = float(calc.GetResults().sc)
        if np.isfinite(value) and -1 <= value <= 1:
            return value, SC_REASONS["available"]
    return np.nan, SC_REASONS["surface_failed"]


def edge_energies(chem, atoms, allowed):
    result = {}
    if not chem["valid"]:
        return result
    graph = chem["p"].energies().energy_graph()
    p2r = {i: ri for ri, i in chem["res_to_pose"].items()}
    for ri, i in chem["res_to_pose"].items():
        ca = int(atoms.res_chain[ri])
        if ca not in allowed:
            continue
        node = graph.get_node(i)
        cursor = node.const_edge_list_begin()
        for _ in range(node.num_edges()):
            j = cursor.dereference().get_other_ind(i)
            cursor.pre_increment()
            rg = p2r[j]
            cg = int(atoms.res_chain[rg])
            if cg not in allowed[ca]:
                continue
            edge = graph.find_energy_edge(i, j)
            emap = edge.fill_energy_map()
            values = [float(emap[t]) for t in chem["terms"]]
            result.setdefault((ca,cg), []).append((ri,rg,*values,min(values[2],0),max(values[2],0)))
    return result


def overlap_features(atoms, ai, gi, d, chem):
    radii = np.array([VDW.get(x, np.nan) for x in atoms.element])
    if not np.isfinite(radii[np.r_[ai, gi]]).all():
        return np.full((len(atoms.res_chain), len(OVERLAP)), np.nan)
    back = np.isin(atoms.name, list(BACKBONE))
    groups = 2 - back[ai].astype(int) - back[gi].astype(int)
    overlap = np.maximum(0, radii[ai] + radii[gi] - d)
    if chem and chem["atom_to_pose"]:
        pair_indices = np.flatnonzero((overlap > 0) & (atoms.name[ai] == "SG") & (atoms.name[gi] == "SG"))
        atom_id = chem["r"].core.id.AtomID
        for i in pair_indices:
            x, y = chem["atom_to_pose"].get(ai[i]), chem["atom_to_pose"].get(gi[i])
            if x and y and chem["p"].conformation().is_bonded(atom_id(x[1],x[0]), atom_id(y[1],y[0])):
                overlap[i] = 0
    out = np.zeros((len(atoms.res_chain), len(OVERLAP)))
    ends = np.r_[atoms.residue[ai], atoms.residue[gi]]
    for category in range(3):
        keep = np.tile(groups == category, 2)
        values = np.tile(overlap, 2)[keep]
        np.maximum.at(out[:,2*category], ends[keep], values)
        np.add.at(out[:,2*category+1], ends[keep], values > CONFIG["overlap_cutoff_angstrom"])
    return out


def residue_counts(a, b, dist, count, cutoff):
    pairs = np.unique(np.column_stack((a[dist <= cutoff], b[dist <= cutoff])), axis=0)
    return np.bincount(pairs.ravel(), minlength=count)


def ratio(value, base, minimum=0.0):
    return value/base if base > 0 and base >= minimum else np.nan


def pair_features(atoms, chain_a, chain_g, by_chain, hits, chem, areas, pair_edges):
    ai, gi, distance, minimum = hits
    n = len(atoms.res_chain)
    a_res, g_res = atoms.residue[ai], atoms.residue[gi]
    sides = np.unique(a_res), np.unique(g_res)
    pair = {name: np.nan for name in PAIR}
    pair.update(min_heavy_distance=minimum, interface_residues_a=len(sides[0]), interface_residues_g=len(sides[1]))
    loc = np.concatenate(sides)
    by_res = {name: np.full(n, np.nan) for name in RESIDUE}
    site_rows, site_features, bond_atoms, bond_values = [], [], [], []
    if not len(loc):
        return pair, 1, SC_REASONS["empty_interface"], sides, by_res, site_rows, site_features, bond_atoms, bond_values, 0
    minima = np.full(n, np.inf)
    np.minimum.at(minima, np.r_[a_res,g_res], np.tile(distance,2))
    by_res["min_heavy_distance"] = minima
    for name, cutoff in (("opposite_residues_le5",5.0),("opposite_residues_le8",8.0)):
        by_res[name] = residue_counts(a_res,g_res,distance,n,cutoff)
    for name, values in zip(OVERLAP, overlap_features(atoms,ai,gi,distance,chem).T):
        by_res[name] = values
    for postfix, rows in zip(("a","g"), sides):
        pair["clashing_fraction_"+postfix] = np.mean(np.max([by_res[name][rows] for name in OVERLAP if "gt04" in name],axis=0)>0)
    negative = 0
    if areas is not None:
        full, after = areas
        delta = np.zeros(len(full))
        for chain, partner in ((chain_a,chain_g),(chain_g,chain_a)):
            ids = by_chain[chain]
            diff = after[partner][ids] - full[ids]
            negative += int(np.count_nonzero(diff < -1e-5))
            diff[(diff < 0) & (diff >= -1e-5)] = 0
            delta[ids] = diff
        by_res["delta_sasa"] = np.bincount(atoms.residue, weights=delta, minlength=n)
        for tag, chain in (("a",chain_a),("g",chain_g)):
            pair["area_"+tag] = delta[by_chain[chain]].sum()
        pair["area_sum"] = pair["area_a"] + pair["area_g"]
        pair["half_area"] = pair["area_sum"]/2
    status = 0 if chem and chem["valid"] and areas is not None else 2
    pair["sc"], sc_status = sc_value(chem, [np.flatnonzero(atoms.res_chain == chain)
                                            for chain in (chain_a,chain_g)]) if chem else (np.nan,2)
    if status:
        return pair, status, sc_status, sides, by_res, site_rows, site_features, bond_atoms, bond_values, negative

    for name, mask in (("nonpolar",chem["nonpolar"]),("polar",chem["donor"] | chem["acceptor"])):
        by_res[name+"_delta_sasa"] = np.bincount(atoms.residue,weights=delta*mask,minlength=n)
        pair[name+"_a"] = (delta*mask)[by_chain[chain_a]].sum()
        pair[name+"_g"] = (delta*mask)[by_chain[chain_g]].sum()
    e = np.asarray(pair_edges,dtype=float).reshape(-1,2+len(ENERGY))
    for i, name in enumerate(ENERGY):
        by_res[name] = np.bincount(e[:,:2].astype(int).ravel(),weights=np.repeat(e[:,i+2],2),minlength=n)
        pair[name] = e[:,i+2].sum()
    for name in ("atr","rep","elec"):
        pair[name+"_per_area"] = ratio(pair["fa_"+name],pair["half_area"],CONFIG["area_floor_angstrom2"])
    for suffix, rows in zip(("a","g"),sides):
        rep = by_res["fa_rep"][rows]
        pair["rep_mean_"+suffix] = np.mean(rep)
        pair["rep_p90_"+suffix] = np.quantile(rep,.90)
    qualified = defaultdict(list)
    strongest = defaultdict(list)
    cross = []
    for donor, acc, en, dd, angle, good, allowed in chem["bonds"]:
        x,y = atoms.chain[[donor,acc]]
        across = (x==chain_a and y==chain_g) or (x==chain_g and y==chain_a)
        if across:
            bond_atoms.append((int(donor),int(acc)))
            bond_values.append((en,dd,angle,good,allowed))
            if allowed:
                strongest[donor].append(en)
                strongest[acc].append(en)
            if good:
                cross.append((int(atoms.residue[donor]),int(atoms.residue[acc]),en,dd,angle))
        if good:
            qualified[donor].append(int(y))
            qualified[acc].append(int(x))
    pair["qualifying_cross_hbonds"] = len(cross)
    pair["qualifying_cross_hbond_energy"] = sum(b[2] for b in cross)
    for name in HB[:3]+UNSAT:
        by_res[name] = np.zeros(n)
    for i,j,en,dd,angle in cross:
        by_res[HB[0]][i] += 1
        by_res[HB[1]][j] += 1
        for ri in (i,j):
            by_res[HB[2]][ri] += en
            if not np.isfinite(by_res[HB[3]][ri]) or en < by_res[HB[3]][ri]:
                for key,val in zip(HB[3:],(en,dd,angle)):
                    by_res[key][ri] = val
    local_mask = np.zeros(n,dtype=bool)
    local_mask[loc] = True
    polar_atoms = np.flatnonzero((chem["donor"]|chem["acceptor"]) & local_mask[atoms.residue])
    for atom in polar_atoms:
        ri, ch = int(atoms.residue[atom]), int(atoms.chain[atom])
        partner = chain_g if ch==chain_a else chain_a
        pre = after[partner][atom]
        linked = qualified[atom]
        sat_cross, sat_same = partner in linked, ch in linked
        sat_other = any(x not in (ch,partner) for x in linked)
        new = full[atom] <= CONFIG["buried_sasa_angstrom2"] < pre
        unsat = new and not linked
        site_rows.append(int(atom))
        site_features.append((full[atom],pre,delta[atom],chem["donor"][atom],chem["acceptor"][atom],
                              chem["charge"][atom],min(strongest[atom],default=np.nan),
                              sat_cross,sat_same,sat_other,new,unsat))
        if new:
            operations = [True, sat_cross, not sat_cross and bool(linked), unsat, unsat and chem["charge"][atom]!=0]
            for pos, good in enumerate(operations):
                if good:
                    by_res[UNSAT[pos]][ri] += 1
                    by_res[UNSAT[pos+5]][ri] += delta[atom]
    for suffix, rows in zip(("a","g"), sides):
        pair["unsatisfied_fraction_"+suffix] = ratio(by_res["unsatisfied"][rows].sum(), by_res["newly_buried"][rows].sum())
    return pair, status, sc_status, sides, by_res, site_rows, site_features, bond_atoms, bond_values, negative


def measure(blob, sequences, chain_names, antibody, antigen, identity):
    clocks = np.zeros(4)
    start = time.perf_counter()
    atoms = read_atoms(blob,sequences,chain_names)
    indices = indexed_atoms(atoms)
    order = [(a,g) for a in antibody for g in antigen]
    geometry = [neighbors(atoms,indices[a],indices[g]) for a,g in order]
    clocks[0] = time.perf_counter()-start
    start = time.perf_counter()
    contacting = {ch for pair,hits in zip(order,geometry) if len(hits[0]) for ch in pair}
    areas = sasa(atoms,indices,contacting) if contacting else None
    clocks[1] = time.perf_counter()-start
    start = time.perf_counter()
    chem = build_chemistry(atoms,identity) if contacting else None
    ed = edge_energies(chem, atoms, {a:set(antigen) for a in antibody}) if chem else {}
    clocks[2] = time.perf_counter()-start
    start = time.perf_counter()
    rows = [pair_features(atoms,a,g,indices,hits,chem,areas,ed.get((a,g),[]))
            for (a,g),hits in zip(order,geometry)]
    clocks[3] = time.perf_counter()-start
    check = None if not chem else {k:chem[k] for k in ("omitted","reconstructed","dropped","drift")}
    if check is not None:
        info = chem["p"].pdb_info()
        check["mapping"] = [(ri, pi, info.chain(pi)) for ri,pi in chem["res_to_pose"].items()]
    return atoms,rows,check,clocks
