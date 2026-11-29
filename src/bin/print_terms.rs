// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// Print the full per-term energy breakdown for one geometry, to compare against
// the official standalone gxtb decomposition (ES1/ES2+3/ES multipole/Ex/...).

use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn main() {
    let xyz = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/water.xyz".to_string());
    let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
    let molecule = Molecule::from_xyz_file(&xyz, CoordinateUnit::Angstrom).expect("xyz");
    let calculator = GxtbCalculator::new(parameters);
    let options = GeneratedScfOptions::default();
    let result = calculator
        .calculate_with_generated_scf(&molecule, options)
        .expect("scf");
    let e = &result.energy;
    println!("== gxtb-rs energy terms ({xyz}) ==");
    println!("increment          {:>18.8}", e.increment);
    println!("repulsion          {:>18.8}", e.repulsion);
    println!("eht_h0             {:>18.8}", e.eht_h0);
    println!("acp                {:>18.8}", e.acp);
    println!("first_order_charge {:>18.8}  (ES1)", e.first_order_charge);
    println!("second_order_charge{:>18.8}", e.second_order_charge);
    println!("third_order_charge {:>18.8}", e.third_order_charge);
    println!("fourth_order_charge{:>18.8}", e.fourth_order_charge);
    println!(
        "aes_multipole      {:>18.8}  (ES multipole)",
        e.aes_multipole
    );
    println!("spin               {:>18.8}", e.spin);
    println!("fock_mfx           {:>18.8}", e.fock_mfx);
    println!("onsite_ofx         {:>18.8}", e.onsite_ofx);
    println!("onsite_vsh         {:>18.8}", e.onsite_vsh);
    println!(
        "Ex(mfx+ofx+vsh)    {:>18.8}  (== standalone Ex Mulliken)",
        e.fock_mfx + e.onsite_ofx + e.onsite_vsh
    );
    println!("d4srev(disp)       {:>18.8}", e.d4srev);
    let electronic = e.eht_h0
        + e.acp
        + e.first_order_charge
        + e.second_order_charge
        + e.third_order_charge
        + e.fourth_order_charge
        + e.aes_multipole
        + e.spin
        + e.fock_mfx
        + e.onsite_ofx
        + e.onsite_vsh;
    println!("electronic(sumSCC) {:>18.8}", electronic);
    println!("TOTAL              {:>18.8}", e.total());
}
