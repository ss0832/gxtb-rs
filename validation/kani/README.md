# Bounded proofs of the index maps

`cargo kani` in this folder checks the functions of `src/index_maps.rs`, the
file the program compiles, with the
[Kani](https://model-checking.github.io/kani/) model checker. Its Rust functions
turn cell numbers, atom pairs and tiles into array positions.

For every input within the bounds given at each proof it shows that a position
stays in range, that no arithmetic overflows, and that

- the cell number and its three indices determine each other,
- differences of cells are cells, add up, and differ for different cells,
- the list of atom pairs has no gap and no repeated entry,
- a loop over tiles visits every element once.

It says nothing about larger inputs than those bounds, or about any value of an
energy. The numerical tests remain the evidence for those. Run it with Kani
0.69.0; it takes about two minutes. Users of the library never need it.
