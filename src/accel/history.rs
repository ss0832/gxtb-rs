// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Operator-history storage for the accelerators (design §12 (the scaling survey), memory).
//!
//! A mixer history holds, per slot, the flattened target Fock and (ADIIS) the
//! density that produced it. Both are symmetric operators, so half of every
//! stored vector repeats the other half. [`HistoryVector`] stores such a
//! vector as its packed upper triangle — one `n(n+1)/2` run per `n × n`
//! block, one block for a restricted operator, two for the concatenated
//! α ⊕ β vectors of the unrestricted drivers — whenever every mirrored pair
//! of words is EQUAL BIT FOR BIT; any other vector is kept as it came.
//!
//! Bit-identity: the accelerators never read the storage directly. They read
//! [`HistoryVector::iter`], which yields the vector's words in the ORIGINAL
//! full-index order, so every dot product, difference and mix sees the same
//! sequence of `f64` values in the same order as over the plain vector, and
//! sums them by the same left fold. The packed form is only admitted after
//! the mirror check above, so each word it yields IS the word it replaced.
//! (`the_packed_history_yields_every_word_in_order`.)

/// Rows expanded per step of a packed iteration: the lower-triangle words of
/// a row live in the packed rows ABOVE it (stride ~n), so a tile of rows is
/// gathered with contiguous reads of those rows instead of one strided read
/// per word.
const TILE_ROWS: usize = 32;

#[derive(Clone, Debug)]
pub(crate) struct HistoryVector {
    storage: Storage,
}

#[derive(Clone, Debug)]
enum Storage {
    Full(Vec<f64>),
    /// `blocks` symmetric `n × n` operators, each as its row-major upper
    /// triangle (`(i, j ≥ i)` at `row_base(n, i) + j`).
    Packed {
        n: usize,
        blocks: usize,
        data: Vec<f64>,
    },
}

/// Index of `(i, 0)` in the packed upper triangle, so that `(i, j ≥ i)` sits
/// at `row_base(n, i) + j`: row `i` starts at `Σ_{k<i} (n − k) = i·n −
/// i(i−1)/2` with its first stored column `i`.
fn row_base(n: usize, i: usize) -> usize {
    i * n - i * (i + 1) / 2
}

/// The block layout under which `len` could be one or two square blocks.
fn square_blocks(len: usize) -> Option<(usize, usize)> {
    for blocks in [1usize, 2] {
        if !len.is_multiple_of(blocks) {
            continue;
        }
        let per_block = len / blocks;
        let n = (per_block as f64).sqrt().round() as usize;
        if n > 0 && n * n == per_block {
            return Some((n, blocks));
        }
    }
    None
}

/// Every mirrored pair of every block equal bit for bit.
fn mirror_symmetric(values: &[f64], n: usize, blocks: usize) -> bool {
    (0..blocks).all(|block| {
        let base = block * n * n;
        (0..n).all(|i| {
            ((i + 1)..n)
                .all(|j| values[base + i * n + j].to_bits() == values[base + j * n + i].to_bits())
        })
    })
}

impl HistoryVector {
    /// Store `values`, packed when it is one or two bitwise-symmetric square
    /// blocks, as given otherwise.
    pub(crate) fn from_slice(values: &[f64]) -> Self {
        match Self::packed(values) {
            Some(storage) => Self { storage },
            None => Self {
                storage: Storage::Full(values.to_vec()),
            },
        }
    }

    /// [`Self::from_slice`] of a vector the caller hands over (kept without a
    /// copy when it cannot be packed).
    pub(crate) fn from_vec(values: Vec<f64>) -> Self {
        match Self::packed(&values) {
            Some(storage) => Self { storage },
            None => Self {
                storage: Storage::Full(values),
            },
        }
    }

    fn packed(values: &[f64]) -> Option<Storage> {
        let (n, blocks) = square_blocks(values.len())?;
        if !mirror_symmetric(values, n, blocks) {
            return None;
        }
        let per_block = n * (n + 1) / 2;
        let mut data = Vec::with_capacity(blocks * per_block);
        for block in 0..blocks {
            let base = block * n * n;
            for i in 0..n {
                data.extend_from_slice(&values[base + i * n + i..base + (i + 1) * n]);
            }
        }
        Some(Storage::Packed { n, blocks, data })
    }

    /// The length of the vector this stands for.
    pub(crate) fn len(&self) -> usize {
        match &self.storage {
            Storage::Full(values) => values.len(),
            Storage::Packed { n, blocks, .. } => blocks * n * n,
        }
    }

    /// The words, in the original full-index order.
    pub(crate) fn iter(&self) -> HistoryIter<'_> {
        match &self.storage {
            Storage::Full(values) => HistoryIter::Full(values.iter()),
            Storage::Packed { n, blocks, data } => HistoryIter::Packed(PackedIter {
                data,
                n: *n,
                blocks: *blocks,
                block: 0,
                next_row: 0,
                tile: Vec::new(),
                position: 0,
            }),
        }
    }

    /// The full vector.
    pub(crate) fn to_vec(&self) -> Vec<f64> {
        match &self.storage {
            Storage::Full(values) => values.clone(),
            Storage::Packed { .. } => self.iter().collect(),
        }
    }
}

/// Equality of the vectors stood for (what `Vec<f64>`'s `==` compared before
/// the storage became packable).
impl PartialEq for HistoryVector {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

pub(crate) enum HistoryIter<'a> {
    Full(std::slice::Iter<'a, f64>),
    Packed(PackedIter<'a>),
}

impl Iterator for HistoryIter<'_> {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<f64> {
        match self {
            Self::Full(values) => values.next().copied(),
            Self::Packed(packed) => packed.next(),
        }
    }
}

pub(crate) struct PackedIter<'a> {
    data: &'a [f64],
    n: usize,
    blocks: usize,
    /// The block and first row of the NEXT tile to expand.
    block: usize,
    next_row: usize,
    /// The current tile: whole rows, row-major, in full-index order.
    tile: Vec<f64>,
    position: usize,
}

impl PackedIter<'_> {
    /// Expand the next tile of rows; `false` once every block is done.
    fn refill(&mut self) -> bool {
        if self.block == self.blocks {
            return false;
        }
        let n = self.n;
        let data = &self.data[self.block * (n * (n + 1) / 2)..];
        let first = self.next_row;
        let last = (first + TILE_ROWS).min(n);
        self.tile.clear();
        self.tile.resize((last - first) * n, 0.0);
        // Columns left of the tile: `(r, j < first)` is `(j, r)`, a
        // contiguous run of packed row `j`.
        for j in 0..first {
            let row = row_base(n, j);
            for r in first..last {
                self.tile[(r - first) * n + j] = data[row + r];
            }
        }
        for r in first..last {
            let out = (r - first) * n;
            // Inside the tile, below the diagonal: `(r, j)` is `(j, r)`.
            for j in first..r {
                self.tile[out + j] = data[row_base(n, j) + r];
            }
            // The diagonal and right of it: packed row `r` itself.
            let row = row_base(n, r);
            self.tile[out + r..out + n].copy_from_slice(&data[row + r..row + n]);
        }
        self.position = 0;
        if last == n {
            self.block += 1;
            self.next_row = 0;
        } else {
            self.next_row = last;
        }
        true
    }
}

impl Iterator for PackedIter<'_> {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<f64> {
        if self.position == self.tile.len() && !self.refill() {
            return None;
        }
        let value = self.tile[self.position];
        self.position += 1;
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    fn symmetric_blocks(n: usize, blocks: usize, seed: &mut u64) -> Vec<f64> {
        let mut values = vec![0.0; blocks * n * n];
        for block in 0..blocks {
            let base = block * n * n;
            for i in 0..n {
                for j in i..n {
                    let value = lcg(seed);
                    values[base + i * n + j] = value;
                    values[base + j * n + i] = value;
                }
            }
        }
        values
    }

    /// Every stored vector reads back word for word, in order: packed for
    /// bitwise-symmetric one- and two-block vectors across tile boundaries
    /// (n below, at and above one tile, and several tiles), kept whole
    /// otherwise.
    #[test]
    fn the_packed_history_yields_every_word_in_order() {
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        for n in [1usize, 2, 3, 31, 32, 33, 64, 70, 97] {
            for blocks in [1usize, 2] {
                let values = symmetric_blocks(n, blocks, &mut seed);
                for stored in [
                    HistoryVector::from_slice(&values),
                    HistoryVector::from_vec(values.clone()),
                ] {
                    assert!(
                        matches!(stored.storage, Storage::Packed { .. }),
                        "n = {n}, blocks = {blocks}: a symmetric vector is packed"
                    );
                    if let Storage::Packed { data, .. } = &stored.storage {
                        assert_eq!(data.len(), blocks * n * (n + 1) / 2);
                    }
                    assert_eq!(stored.len(), values.len());
                    let read: Vec<f64> = stored.iter().collect();
                    assert_eq!(read.len(), values.len());
                    for (k, (a, b)) in read.iter().zip(values.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "n = {n}, blocks = {blocks}, word {k}"
                        );
                    }
                    let whole = stored.to_vec();
                    assert!(
                        whole
                            .iter()
                            .zip(values.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                // One mirrored pair differing in the last bit (or in the sign
                // of a zero) keeps the vector whole.
                if n > 1 {
                    let mut asymmetric = values.clone();
                    let k = (blocks - 1) * n * n + (n - 1);
                    asymmetric[k] = f64::from_bits(asymmetric[k].to_bits() ^ 1);
                    let stored = HistoryVector::from_slice(&asymmetric);
                    assert!(matches!(stored.storage, Storage::Full(_)));
                    assert!(
                        stored
                            .iter()
                            .zip(asymmetric.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    let mut signed_zero = symmetric_blocks(n, blocks, &mut seed);
                    signed_zero[1] = 0.0;
                    signed_zero[n] = -0.0;
                    assert!(matches!(
                        HistoryVector::from_slice(&signed_zero).storage,
                        Storage::Full(_)
                    ));
                }
            }
        }
        // Not one or two square blocks: kept whole.
        let odd: Vec<f64> = (0..97).map(|_| lcg(&mut seed)).collect();
        let stored = HistoryVector::from_vec(odd.clone());
        assert!(matches!(stored.storage, Storage::Full(_)));
        assert_eq!(stored.to_vec(), odd);
    }
}
