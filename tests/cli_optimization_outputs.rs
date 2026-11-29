// This file is part of gxtb-rs.
//! Output paths must select a destination without adding an optimization stage.
use std::process::Command;

#[test]
fn cell_output_and_trajectory_do_not_start_a_fixed_cell_stage() {
    let directory = std::env::temp_dir().join(format!("gxtb-cell-output-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let input = directory.join("lif.xyz");
    std::fs::write(&input,
        "2\nLattice=\"0 2.0135 2.0135 2.0135 0 2.0135 2.0135 2.0135 0\" pbc=\"T T T\"\nLi 0 0 0\nF 2.0135 2.0135 2.0135\n").unwrap();
    let output = directory.join("final.xyz");
    let trajectory = directory.join("trajectory.xyz");
    let result = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .arg(&input)
        .args([
            "--params",
            "data/parameters",
            "--cell-opt",
            "--cell-opt-fmax",
            "1",
            "--cell-opt-smax",
            "1",
            "--opt-output",
        ])
        .arg(&output)
        .arg("--opt-traj")
        .arg(&trajectory)
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        result.status.success(),
        "{}\n{}",
        stdout,
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        !stdout.lines().any(|line| line.starts_with("optimization:")),
        "{stdout}"
    );
    assert!(
        stdout.contains("cell optimization")
            || stdout.contains("cell optimization:")
            || stdout.contains("cell-optimization:"),
        "{stdout}"
    );
    assert!(output.is_file() && trajectory.is_file());
    assert!(
        std::fs::read_to_string(&output)
            .unwrap()
            .contains("Lattice=")
    );
    // The directory was created solely by this test.
    std::fs::remove_dir_all(directory).unwrap();
}
