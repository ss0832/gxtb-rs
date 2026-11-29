// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::fs;
use std::path::Path;

use crate::error::{GxtbError, Result};

/// Angstrom → bohr, `1 / a_0` with `a_0 = 0.529_177_210_903 Å` (**CODATA
/// 2018**).
///
/// THE ONLY Angstrom↔bohr conversion in this project, and it is exported to
/// Python (`gxtb_rs.BOHR_PER_ANGSTROM`) so the ASE wrapper uses THIS number
/// rather than `ase.units.Bohr`, which is an older CODATA and differs by
/// 6.41e-10 relative. Two constants is a geometry disagreement between
/// surfaces: measured on water, that 6.41e-10 shift moves the energy by
/// 1.12e-13 relative and β by **4.13e-9** relative (a 6.4× amplification
/// here; design §739 records ~5000× on another fixture, where a third
/// derivative amplified a 4e-10 geometry shift into a visible sixth-digit
/// mismatch). Compliance a review: the CODATA year was undocumented
/// and `python/gxtb_rs/gxtb_ase.py` carried two further hard-coded copies.
///
/// If this is ever updated to a newer CODATA, every stored reference energy
/// in the test suite moves in its last digits — that is a deliberate change,
/// not a maintenance one.
pub const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_625_770_2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordinateUnit {
    Bohr,
    Angstrom,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Atom {
    pub atomic_number: u8,
    pub position: [f64; 3],
}

/// Per-axis periodicity mask of a cell: which of the three lattice vectors
/// are genuine repeat directions (`T`) and which merely span a vacuum region
/// (`F`). Carried by [`crate::periodic::Lattice`] — image enumeration,
/// neighbour cutoffs, the softmin exchange window, supercell replication and
/// k grids all read it, so a non-periodic axis contributes only the `n = 0`
/// image everywhere.
///
/// The all-`false` mask is NOT a value of this type: a cell with no periodic
/// axis is a molecule, and the crate expresses that by carrying no cell at all
/// (so the molecular path stays structurally — hence bit — identical to the
/// pre-PBC code). [`Periodicity::new`] refuses it; the extended-XYZ reader and
/// the CLI map `pbc="F F F"` to "no cell".
///
/// `T T T` is the 3D bulk the crate has always computed. `T T F` (and
/// permutations) is a slab, `T F F` a chain. The electrostatics of the two
/// reduced cases stays on the 3D Ewald sum over the vacuum-padded cell and is
/// GATED post-SCF ([`crate::periodic::reduced`]): the run either meets the
/// measured stack-interaction bound or is refused with a typed error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Periodicity([bool; 3]);

impl Periodicity {
    /// The 3D bulk mask `T T T` (the historical, and default, cell).
    pub const BULK: Periodicity = Periodicity([true, true, true]);

    /// Validate a raw mask. Refuses the all-`false` mask (see the type docs).
    pub fn new(axes: [bool; 3]) -> Result<Self> {
        if axes == [false; 3] {
            return Err(GxtbError::InvalidInput(
                "a cell with no periodic axis (pbc F F F) is a molecule: drop the Lattice \
                 instead of attaching a cell to it"
                    .to_string(),
            ));
        }
        Ok(Self(axes))
    }

    /// The 3D bulk mask.
    pub fn bulk() -> Self {
        Self::BULK
    }

    /// The raw `[x, y, z]` flags.
    pub fn axes(self) -> [bool; 3] {
        self.0
    }

    /// Is lattice vector `axis` (0, 1, 2) a repeat direction?
    pub fn is_periodic(self, axis: usize) -> bool {
        self.0[axis]
    }

    /// `T T T`.
    pub fn is_bulk(self) -> bool {
        self.0 == [true; 3]
    }

    /// Number of periodic axes (1, 2 or 3).
    pub fn dimension(self) -> usize {
        self.0.iter().filter(|flag| **flag).count()
    }

    /// The indices of the periodic lattice vectors, in order.
    pub fn periodic_axes(self) -> Vec<usize> {
        (0..3).filter(|axis| self.0[*axis]).collect()
    }

    /// The indices of the non-periodic (vacuum) lattice vectors, in order.
    pub fn vacuum_axes(self) -> Vec<usize> {
        (0..3).filter(|axis| !self.0[*axis]).collect()
    }

    /// "bulk" / "slab" / "chain".
    pub fn kind_label(self) -> &'static str {
        match self.dimension() {
            3 => "bulk",
            2 => "slab",
            _ => "chain",
        }
    }

    /// Parse three `T`/`F` (also `true`/`false`, `1`/`0`, case-insensitive)
    /// flags — the extended-XYZ `pbc="T T F"` spelling and the CLI's
    /// `--pbc T T F`. Returns the RAW mask (all-`false` is a legitimate
    /// spelling of "molecule" here; [`Periodicity::new`] is where it is
    /// refused as a cell mask).
    pub fn parse_flags(fields: &[&str]) -> Result<[bool; 3]> {
        if fields.len() != 3 {
            return Err(GxtbError::InvalidInput(format!(
                "pbc needs exactly 3 flags (one per lattice vector), got {} in {fields:?}",
                fields.len()
            )));
        }
        let mut mask = [false; 3];
        for (axis, field) in fields.iter().enumerate() {
            mask[axis] = match field.trim().to_ascii_lowercase().as_str() {
                "t" | "true" | "1" => true,
                "f" | "false" | "0" => false,
                other => {
                    return Err(GxtbError::InvalidInput(format!(
                        "invalid pbc flag '{other}' (use T or F)"
                    )));
                }
            };
        }
        Ok(mask)
    }

    /// The `T T F` spelling of a raw mask (shared by the extended-XYZ writer,
    /// the CLI report and error messages).
    pub fn flags_string(axes: [bool; 3]) -> String {
        axes.iter()
            .map(|flag| if *flag { "T" } else { "F" })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl std::fmt::Display for Periodicity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&Self::flags_string(self.0))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Molecule {
    atoms: Vec<Atom>,
    total_charge: i32,
    spin_multiplicity: u8,
    /// Periodic cell (None = molecular; every pre-PBC code path sees exactly
    /// the old behavior). The cell carries its own per-axis [`Periodicity`];
    /// a cell is present only when at least one axis is periodic.
    cell: Option<crate::periodic::Lattice>,
}

impl Molecule {
    pub fn new(atoms: Vec<Atom>, total_charge: i32) -> Result<Self> {
        Self::with_charge_and_multiplicity(atoms, total_charge, 1)
    }

    pub fn with_charge_and_multiplicity(
        atoms: Vec<Atom>,
        total_charge: i32,
        spin_multiplicity: u8,
    ) -> Result<Self> {
        if atoms.is_empty() {
            return Err(GxtbError::InvalidInput(
                "molecule must contain at least one atom".to_string(),
            ));
        }
        for (atom, entry) in atoms.iter().enumerate() {
            for (axis, value) in entry.position.iter().enumerate() {
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "atom {} axis {} has non-finite coordinate {value}",
                        atom + 1,
                        ["x", "y", "z"][axis]
                    )));
                }
            }
        }
        if spin_multiplicity == 0 {
            return Err(GxtbError::InvalidInput(
                "spin multiplicity must be at least 1".to_string(),
            ));
        }
        Ok(Self {
            atoms,
            total_charge,
            spin_multiplicity,
            cell: None,
        })
    }

    /// Attach a periodic cell (builder style). The cell's own
    /// [`Periodicity`] decides which axes repeat; `Lattice::new` builds the
    /// 3D bulk, `Lattice::with_periodicity` a slab or chain.
    pub fn with_cell(mut self, cell: crate::periodic::Lattice) -> Self {
        self.cell = Some(cell);
        self
    }

    /// The periodic cell, if any (None = molecular).
    pub fn cell(&self) -> Option<&crate::periodic::Lattice> {
        self.cell.as_ref()
    }

    /// The per-axis periodicity of the cell (`None` = molecular).
    pub fn periodicity(&self) -> Option<Periodicity> {
        self.cell.as_ref().map(|cell| cell.periodicity())
    }

    /// Replace or remove the periodic cell.
    pub fn set_cell(&mut self, cell: Option<crate::periodic::Lattice>) {
        self.cell = cell;
    }

    pub fn from_xyz_file(path: impl AsRef<Path>, unit: CoordinateUnit) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_xyz_str(&text, unit)
    }

    /// [`Self::from_xyz_file`] with a command-line `--pbc` mask to reconcile
    /// against the file — see [`Self::from_xyz_str_with_pbc`].
    pub fn from_xyz_file_with_pbc(
        path: impl AsRef<Path>,
        unit: CoordinateUnit,
        pbc_override: Option<[bool; 3]>,
    ) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_xyz_str_with_pbc(&text, unit, pbc_override)
    }

    /// Parse an (extended) XYZ text. Equivalent to
    /// [`Self::from_xyz_str_with_pbc`] with no command-line mask.
    pub fn from_xyz_str(text: &str, unit: CoordinateUnit) -> Result<Self> {
        Self::from_xyz_str_with_pbc(text, unit, None)
    }

    /// Parse an (extended) XYZ text, reconciling the file's periodicity with
    /// an optional command-line mask (`--pbc T T F`).
    ///
    /// Extended-XYZ periodicity: `Lattice="ax ay az bx by bz cx cy cz"` (ASE
    /// row-vector convention, SAME unit as the coordinates) and an optional
    /// `pbc="T T F"`. The rules, in order:
    ///
    /// * `Lattice=` without `pbc=` is the 3D bulk (ASE's own default for a
    ///   lattice with no `pbc` key).
    /// * `pbc="F F F"` with a `Lattice=` is a MOLECULE — the lattice is
    ///   dropped, exactly as ASE treats a non-periodic `Atoms` with a box.
    /// * `pbc=` requesting any periodic axis without a `Lattice=` is an error.
    /// * A command-line mask is accepted when the file does not declare
    ///   `pbc=` (it then decides, with the file's lattice), or when it agrees
    ///   with the file's declaration. A DISAGREEMENT is a typed error, not a
    ///   precedence rule: the two spellings name different physical systems.
    /// * A command-line mask requesting periodicity for a file with no
    ///   `Lattice=` is an error (there is nothing to be periodic in).
    pub fn from_xyz_str_with_pbc(
        text: &str,
        unit: CoordinateUnit,
        pbc_override: Option<[bool; 3]>,
    ) -> Result<Self> {
        let mut lines = text.lines();
        let nat_line = lines.next().ok_or_else(|| GxtbError::Parse {
            source: "missing atom count line".to_string(),
            line: Some(1),
        })?;
        let nat: usize = nat_line.trim().parse().map_err(|_| GxtbError::Parse {
            source: format!("invalid atom count '{nat_line}'"),
            line: Some(1),
        })?;

        let comment = lines.next().unwrap_or("");
        let metadata = parse_xyz_metadata(comment)?;
        let (total_charge, spin_multiplicity) = (metadata.total_charge, metadata.spin_multiplicity);
        let scale = match unit {
            CoordinateUnit::Bohr => 1.0,
            CoordinateUnit::Angstrom => BOHR_PER_ANGSTROM,
        };

        let mut atoms = Vec::with_capacity(nat);
        for (offset, line) in lines.take(nat).enumerate() {
            let line_no = offset + 3;
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() < 4 {
                return Err(GxtbError::Parse {
                    source: "XYZ atom line needs symbol and three coordinates".to_string(),
                    line: Some(line_no),
                });
            }
            let atomic_number = atomic_number(fields[0]).ok_or_else(|| GxtbError::Parse {
                source: format!("unknown element symbol '{}'", fields[0]),
                line: Some(line_no),
            })?;
            let x = parse_f64(fields[1], line_no)? * scale;
            let y = parse_f64(fields[2], line_no)? * scale;
            let z = parse_f64(fields[3], line_no)? * scale;
            atoms.push(Atom {
                atomic_number,
                position: [x, y, z],
            });
        }

        if atoms.len() != nat {
            return Err(GxtbError::Parse {
                source: format!("expected {nat} atoms, found {}", atoms.len()),
                line: None,
            });
        }

        let mut molecule =
            Self::with_charge_and_multiplicity(atoms, total_charge, spin_multiplicity)?;
        // Reconcile the file's `pbc=` with the command-line mask (rules in the
        // doc comment above). `file_pbc` is the file's EXPLICIT declaration.
        let file_pbc = metadata.pbc;
        let mask: Option<[bool; 3]> = match (file_pbc, pbc_override) {
            (Some(file), Some(cli)) if file != cli => {
                return Err(GxtbError::InvalidInput(format!(
                    "periodicity disagreement: the input declares pbc=\"{}\" but the command \
                     line says --pbc {} — these name different systems, so neither is taken \
                     to override the other; remove one of them",
                    Periodicity::flags_string(file),
                    Periodicity::flags_string(cli),
                )));
            }
            (Some(file), _) => Some(file),
            (None, Some(cli)) => Some(cli),
            (None, None) => None,
        };
        match (metadata.lattice, mask) {
            // `Lattice=` alone: the 3D bulk (ASE's default for a lattice with
            // no `pbc` key).
            (Some(rows), None) => {
                let scaled = rows.map(|row| row.map(|value| value * scale));
                molecule.set_cell(Some(crate::periodic::Lattice::new(scaled)?));
            }
            // `pbc="F F F"` with a lattice is a molecule in a box: no cell.
            (Some(_), Some([false, false, false])) => {}
            (Some(rows), Some(mask)) => {
                let scaled = rows.map(|row| row.map(|value| value * scale));
                let periodicity = Periodicity::new(mask)?;
                molecule.set_cell(Some(crate::periodic::Lattice::with_periodicity(
                    scaled,
                    periodicity,
                )?));
            }
            (None, Some(mask)) if mask != [false, false, false] => {
                let source = if file_pbc.is_some() {
                    "pbc requests periodicity but no Lattice= was given".to_string()
                } else {
                    format!(
                        "--pbc {} requests periodicity but the input has no Lattice= \
                         (there is no cell to be periodic in)",
                        Periodicity::flags_string(mask)
                    )
                };
                return Err(GxtbError::Parse {
                    source,
                    line: Some(2),
                });
            }
            (None, _) => {}
        }
        Ok(molecule)
    }

    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub fn total_charge(&self) -> i32 {
        self.total_charge
    }

    pub fn spin_multiplicity(&self) -> u8 {
        self.spin_multiplicity
    }

    pub fn atomic_numbers(&self) -> Vec<u8> {
        self.atoms.iter().map(|atom| atom.atomic_number).collect()
    }

    pub fn displacement(&self, i: usize, j: usize) -> [f64; 3] {
        let ri = self.atoms[i].position;
        let rj = self.atoms[j].position;
        [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]]
    }

    pub fn distance(&self, i: usize, j: usize) -> f64 {
        norm(self.displacement(i, j))
    }
}

pub fn zero_gradient(natoms: usize) -> Vec<[f64; 3]> {
    vec![[0.0; 3]; natoms]
}

pub fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn scale(v: [f64; 3], factor: f64) -> [f64; 3] {
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

pub fn add_scaled(target: &mut [f64; 3], v: [f64; 3], factor: f64) {
    target[0] += factor * v[0];
    target[1] += factor * v[1];
    target[2] += factor * v[2];
}

fn parse_f64(value: &str, line: usize) -> Result<f64> {
    value.parse().map_err(|_| GxtbError::Parse {
        source: format!("invalid floating-point value '{value}'"),
        line: Some(line),
    })
}

#[derive(Clone, Debug)]
struct XyzMetadata {
    total_charge: i32,
    spin_multiplicity: u8,
    /// Row lattice vectors in the FILE's coordinate unit (extended XYZ).
    lattice: Option<[[f64; 3]; 3]>,
    pbc: Option<[bool; 3]>,
}

/// Split an extended-XYZ comment line into `key=value` pairs. Values may be
/// double-quoted to contain whitespace (`Lattice="ax ay az ..."`); bare
/// tokens without `=` are ignored.
fn split_metadata_tokens(comment: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut chars = comment.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let mut key = String::new();
        let mut has_value = false;
        for c in chars.by_ref() {
            if c == '=' {
                has_value = true;
                break;
            }
            if c.is_whitespace() {
                break;
            }
            key.push(c);
        }
        if !has_value {
            continue;
        }
        let mut value = String::new();
        if chars.peek() == Some(&'"') {
            chars.next();
            for c in chars.by_ref() {
                if c == '"' {
                    break;
                }
                value.push(c);
            }
        } else {
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                value.push(c);
                chars.next();
            }
        }
        pairs.push((key, value));
    }
    pairs
}

fn parse_xyz_metadata(comment: &str) -> Result<XyzMetadata> {
    let mut metadata = XyzMetadata {
        total_charge: 0,
        spin_multiplicity: 1,
        lattice: None,
        pbc: None,
    };

    for (key, value) in split_metadata_tokens(comment) {
        let key = key.trim().to_ascii_lowercase();
        let value = value.as_str();
        match key.as_str() {
            "charge" | "q" | "total_charge" => {
                metadata.total_charge = value.parse().map_err(|_| GxtbError::Parse {
                    source: format!("invalid total charge '{value}'"),
                    line: Some(2),
                })?;
            }
            "multiplicity" | "mult" | "spin_multiplicity" => {
                metadata.spin_multiplicity = parse_spin_multiplicity(value)?;
            }
            "uhf" => {
                let unpaired: u8 = value.parse().map_err(|_| GxtbError::Parse {
                    source: format!("invalid unpaired-electron count '{value}'"),
                    line: Some(2),
                })?;
                metadata.spin_multiplicity =
                    unpaired.checked_add(1).ok_or_else(|| GxtbError::Parse {
                        source: format!("invalid unpaired-electron count '{value}'"),
                        line: Some(2),
                    })?;
            }
            "lattice" => {
                let fields: Vec<&str> = value.split_whitespace().collect();
                if fields.len() != 9 {
                    return Err(GxtbError::Parse {
                        source: format!(
                            "Lattice= needs 9 whitespace-separated components, got {}",
                            fields.len()
                        ),
                        line: Some(2),
                    });
                }
                let mut rows = [[0.0; 3]; 3];
                for (index, field) in fields.iter().enumerate() {
                    rows[index / 3][index % 3] = field.parse().map_err(|_| GxtbError::Parse {
                        source: format!("invalid Lattice component '{field}'"),
                        line: Some(2),
                    })?;
                }
                metadata.lattice = Some(rows);
            }
            "pbc" => {
                let fields: Vec<&str> = value.split_whitespace().collect();
                let pbc = Periodicity::parse_flags(&fields).map_err(|err| GxtbError::Parse {
                    source: format!("pbc=\"{value}\": {err}"),
                    line: Some(2),
                })?;
                metadata.pbc = Some(pbc);
            }
            _ => {}
        }
    }

    Ok(metadata)
}

fn parse_spin_multiplicity(value: &str) -> Result<u8> {
    let spin_multiplicity: u8 = value.parse().map_err(|_| GxtbError::Parse {
        source: format!("invalid spin multiplicity '{value}'"),
        line: Some(2),
    })?;
    if spin_multiplicity == 0 {
        return Err(GxtbError::Parse {
            source: "spin multiplicity must be at least 1".to_string(),
            line: Some(2),
        });
    }
    Ok(spin_multiplicity)
}

pub fn atomic_number(symbol: &str) -> Option<u8> {
    let normalized = normalize_symbol(symbol);
    ELEMENTS
        .iter()
        .position(|entry| *entry == normalized)
        .and_then(|index| u8::try_from(index).ok())
        .filter(|index| *index > 0)
}

pub fn element_symbol(atomic_number: u8) -> Option<&'static str> {
    ELEMENTS.get(usize::from(atomic_number)).copied()
}

fn normalize_symbol(symbol: &str) -> String {
    let mut chars = symbol.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut normalized = String::new();
    normalized.extend(first.to_uppercase());
    normalized.extend(chars.flat_map(|c| c.to_lowercase()));
    normalized
}

const ELEMENTS: [&str; 119] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xyz_rejects_nonfinite_converted_atom_coordinates() {
        for (unit, invalid) in [
            (CoordinateUnit::Bohr, "NaN"),
            (CoordinateUnit::Bohr, "inf"),
            (CoordinateUnit::Angstrom, "-inf"),
            (CoordinateUnit::Angstrom, "1.7e308"),
        ] {
            let input = format!("2\n\nH 0.0 0.0 0.0\nH 0.0 {invalid} 0.74\n");
            let error = Molecule::from_xyz_str(&input, unit).unwrap_err();
            assert!(matches!(error, GxtbError::InvalidInput(message)
                if message.contains("atom 2 axis y") && message.contains("non-finite")));
        }
        let valid =
            Molecule::from_xyz_str("2\n\nH 0 0 0\nH 0 0 0.74\n", CoordinateUnit::Angstrom).unwrap();
        assert!((valid.atoms()[1].position[2] - 1.398397332223314).abs() < 2e-7);
    }

    #[test]
    fn xyz_comment_parses_charge_and_multiplicity() {
        let molecule = Molecule::from_xyz_str(
            "1\ncharge=-1 multiplicity=2\nCl 0.0 0.0 0.0\n",
            CoordinateUnit::Bohr,
        )
        .unwrap();
        assert_eq!(molecule.total_charge(), -1);
        assert_eq!(molecule.spin_multiplicity(), 2);
    }

    #[test]
    fn xyz_comment_parses_uhf_as_multiplicity() {
        let molecule =
            Molecule::from_xyz_str("1\nq=1 uhf=2\nH 0.0 0.0 0.0\n", CoordinateUnit::Bohr).unwrap();
        assert_eq!(molecule.total_charge(), 1);
        assert_eq!(molecule.spin_multiplicity(), 3);
    }

    #[test]
    fn extended_xyz_lattice_parses_and_scales() {
        // Å input: both positions and the lattice convert to Bohr.
        let text = "2\nLattice=\"4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0\" pbc=\"T T T\" charge=0\n\
                    Na 0.0 0.0 0.0\nCl 2.0 2.0 2.0\n";
        let molecule = Molecule::from_xyz_str(text, CoordinateUnit::Angstrom).unwrap();
        let cell = molecule.cell().expect("cell");
        assert!((cell.vectors()[0][0] - 4.0 * BOHR_PER_ANGSTROM).abs() < 1.0e-12);
        assert!((cell.volume() - (4.0 * BOHR_PER_ANGSTROM).powi(3)).abs() < 1.0e-8);
        assert!((molecule.atoms()[1].position[0] - 2.0 * BOHR_PER_ANGSTROM).abs() < 1.0e-12);
        // charge= still parsed next to the quoted value.
        assert_eq!(molecule.total_charge(), 0);
    }

    #[test]
    fn plain_xyz_has_no_cell() {
        let molecule =
            Molecule::from_xyz_str("1\n\nH 0.0 0.0 0.0\n", CoordinateUnit::Bohr).unwrap();
        assert!(molecule.cell().is_none());
    }

    #[test]
    fn partial_pbc_is_a_slab_or_chain_and_all_false_is_a_molecule() {
        let slab = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T F\"\nH 0 0 0\n";
        let molecule = Molecule::from_xyz_str(slab, CoordinateUnit::Angstrom).unwrap();
        let periodicity = molecule.periodicity().expect("slab carries a cell");
        assert_eq!(periodicity.axes(), [true, true, false]);
        assert_eq!(periodicity.dimension(), 2);
        assert_eq!(periodicity.kind_label(), "slab");
        assert_eq!(periodicity.to_string(), "T T F");

        let chain = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"F 1 false\"\nH 0 0 0\n";
        let molecule = Molecule::from_xyz_str(chain, CoordinateUnit::Angstrom).unwrap();
        assert_eq!(molecule.periodicity().unwrap().axes(), [false, true, false]);
        assert_eq!(molecule.periodicity().unwrap().kind_label(), "chain");

        // ASE writes a molecule in a box as Lattice= + pbc="F F F": no cell.
        let boxed = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"F F F\"\nH 0 0 0\n";
        let molecule = Molecule::from_xyz_str(boxed, CoordinateUnit::Angstrom).unwrap();
        assert!(molecule.cell().is_none());

        // Periodicity without a lattice is still refused.
        let no_lattice = "1\npbc=\"T T T\"\nH 0 0 0\n";
        assert!(Molecule::from_xyz_str(no_lattice, CoordinateUnit::Angstrom).is_err());
        let bad_flag = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T X\"\nH 0 0 0\n";
        assert!(Molecule::from_xyz_str(bad_flag, CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn periodicity_type_refuses_the_all_false_mask() {
        assert!(Periodicity::new([false; 3]).is_err());
        assert!(Periodicity::new([true, false, false]).is_ok());
        assert_eq!(Periodicity::bulk().axes(), [true; 3]);
        assert!(Periodicity::BULK.is_bulk());
        assert_eq!(
            Periodicity::new([true, false, true]).unwrap().vacuum_axes(),
            vec![1]
        );
        assert_eq!(
            Periodicity::new([false, false, true])
                .unwrap()
                .periodic_axes(),
            vec![2]
        );
        assert_eq!(
            Periodicity::parse_flags(&["T", "0", "true"]).unwrap(),
            [true, false, true]
        );
        assert!(Periodicity::parse_flags(&["T", "T"]).is_err());
    }

    /// The command-line mask: decides when the file is silent, must agree
    /// when the file speaks, and cannot conjure a cell.
    #[test]
    fn command_line_pbc_reconciles_with_the_file() {
        let silent = "1\nLattice=\"4 0 0 0 4 0 0 0 4\"\nH 0 0 0\n";
        let bulk = Molecule::from_xyz_str_with_pbc(silent, CoordinateUnit::Bohr, None).unwrap();
        assert!(bulk.periodicity().unwrap().is_bulk());
        let slab = Molecule::from_xyz_str_with_pbc(
            silent,
            CoordinateUnit::Bohr,
            Some([true, true, false]),
        )
        .unwrap();
        assert_eq!(slab.periodicity().unwrap().axes(), [true, true, false]);
        let dropped =
            Molecule::from_xyz_str_with_pbc(silent, CoordinateUnit::Bohr, Some([false; 3]))
                .unwrap();
        assert!(dropped.cell().is_none());

        let declared = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T T\"\nH 0 0 0\n";
        let agree =
            Molecule::from_xyz_str_with_pbc(declared, CoordinateUnit::Bohr, Some([true; 3]))
                .unwrap();
        assert!(agree.periodicity().unwrap().is_bulk());
        let disagree = Molecule::from_xyz_str_with_pbc(
            declared,
            CoordinateUnit::Bohr,
            Some([true, true, false]),
        );
        match disagree {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(message.contains("disagreement"), "{message}");
            }
            other => panic!("expected a typed disagreement error, got {other:?}"),
        }

        let plain = "1\n\nH 0 0 0\n";
        assert!(
            Molecule::from_xyz_str_with_pbc(
                plain,
                CoordinateUnit::Bohr,
                Some([true, false, false])
            )
            .is_err()
        );
        let still_molecule =
            Molecule::from_xyz_str_with_pbc(plain, CoordinateUnit::Bohr, Some([false; 3])).unwrap();
        assert!(still_molecule.cell().is_none());
    }
}
