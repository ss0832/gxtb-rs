// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The state of an unfinished response fit ([`super::response_fit::fit_from`])
//! and its file.
//!
//! The file is written after every epoch and holds everything the next epoch
//! depends on, so a fit that was stopped goes on to the same weights, bit for
//! bit, as one that was not.

use std::path::Path;

use super::layers::SplitMix64;
use super::response_fit::FitOptimizer;
use crate::error::{GxtbError, Result};

const MAGIC: &[u8; 8] = b"GXFIT\0\0\x01";

/// Where a fit stands after a whole number of epochs.
#[derive(Clone, Debug, PartialEq)]
pub struct FitProgress {
    /// Epochs completed.
    pub epoch: usize,
    /// The weights of the last step (the result of a fit is their average).
    pub weights: Vec<f64>,
    pub(super) optimizer: FitOptimizer,
    pub(super) order: Vec<usize>,
    pub(super) rng: SplitMix64,
}

/// A stopped run of `gxtb-rs-train fit`.
#[derive(Clone, Debug, PartialEq)]
pub struct FitState {
    /// Fingerprint of the data, the options and the initial weights.
    pub contract: u128,
    /// The round `progress` belongs to.
    pub round: usize,
    /// The best validation figure of that round so far.
    pub best: f64,
    /// The weights at which the responses of rounds 1, 2, ... were computed.
    pub anchors: Vec<Vec<f64>>,
    /// The fit of that round.
    pub progress: FitProgress,
}

impl FitState {
    /// Write the file, replacing an earlier one in a single step.
    ///
    /// # Errors
    /// An I/O error.
    pub fn save(&self, path: &Path) -> Result<()> {
        let p = &self.progress;
        let mut bytes = MAGIC.to_vec();
        bytes.extend(self.contract.to_le_bytes());
        let mut word = |value: u64| bytes.extend(value.to_le_bytes());
        for value in [self.round, p.epoch, p.optimizer.step, p.order.len()] {
            word(value as u64);
        }
        word(p.rng.state());
        word(self.best.to_bits());
        word(p.weights.len() as u64);
        word(self.anchors.len() as u64);
        for &row in &p.order {
            word(row as u64);
        }
        let blocks = [
            &p.weights,
            &p.optimizer.first,
            &p.optimizer.second,
            &p.optimizer.average,
        ];
        for value in blocks.into_iter().chain(&self.anchors).flatten() {
            word(value.to_bits());
        }
        let sum = checksum(&bytes);
        bytes.extend(sum.to_le_bytes());

        let failed = |error: std::io::Error| {
            GxtbError::InvalidInput(format!("cannot write {}: {error}", path.display()))
        };
        let mut partial = path.as_os_str().to_owned();
        partial.push(".partial");
        std::fs::write(&partial, bytes).map_err(failed)?;
        std::fs::rename(&partial, path).map_err(failed)
    }

    /// Read the file of a fit with this `contract`; `None` when there is none.
    ///
    /// # Errors
    /// A damaged file, or one of other data, options or initial weights.
    pub fn load(path: &Path, contract: u128) -> Result<Option<Self>> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(GxtbError::InvalidInput(format!(
                    "cannot read {}: {error}",
                    path.display()
                )));
            }
        };
        let state = Self::parse(&bytes).ok_or_else(|| {
            GxtbError::InvalidInput(format!("{} is not a whole fit state", path.display()))
        })?;
        if state.contract != contract {
            return Err(GxtbError::InvalidInput(format!(
                "{} belongs to a fit with other data, options or initial weights; without \
                 --continue the fit starts anew",
                path.display()
            )));
        }
        Ok(Some(state))
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
        if checksum(body) != u64::from_le_bytes(sum.try_into().ok()?) {
            return None;
        }
        let body = body.strip_prefix(MAGIC)?;
        let (contract, words) = body.split_at_checked(16)?;
        if words.len() % 8 != 0 {
            return None;
        }
        let mut words = words
            .chunks_exact(8)
            .map(|w| u64::from_le_bytes(w.try_into().expect("8 bytes")));
        let mut count = || usize::try_from(words.next()?).ok();
        let (round, epoch, step, rows) = (count()?, count()?, count()?, count()?);
        let (rng, best) = (words.next()?, f64::from_bits(words.next()?));
        let mut count = || usize::try_from(words.next()?).ok();
        let (width, anchors) = (count()?, count()?);
        let expected = width.checked_mul(anchors.checked_add(4)?)?.checked_add(rows)?;
        if words.len() != expected {
            return None;
        }
        let order: Vec<usize> = words.by_ref().take(rows).map(|w| w as usize).collect();
        let mut seen = vec![false; rows];
        for &row in &order {
            if std::mem::replace(seen.get_mut(row)?, true) {
                return None;
            }
        }
        let mut block = || -> Vec<f64> { words.by_ref().take(width).map(f64::from_bits).collect() };
        let weights = block();
        let (first, second, average) = (block(), block(), block());
        Some(Self {
            contract: u128::from_le_bytes(contract.try_into().ok()?),
            round,
            best,
            progress: FitProgress {
                epoch,
                weights,
                optimizer: FitOptimizer {
                    first,
                    second,
                    average,
                    unit: Vec::new(),
                    step,
                },
                order,
                rng: SplitMix64::new(rng),
            },
            anchors: (0..anchors).map(|_| block()).collect(),
        })
    }
}

/// FNV-1a.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |sum, &byte| {
        (sum ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::response_fit::tests::{small_model, synthetic};
    use crate::nn::response_fit::{FitOptions, FitSet, fit_from};

    /// Fit from `progress` and stop once `stop` epochs are complete. Returns
    /// the state at the end and the resulting weights if the fit was whole.
    fn run(
        set: &FitSet,
        options: &FitOptions,
        progress: Option<FitProgress>,
        stop: usize,
    ) -> (Option<FitState>, Option<Vec<u64>>, Vec<u64>) {
        let mut model = small_model(3);
        let mut state = None;
        let mut losses = Vec::new();
        let done = fit_from(set, &mut model, options, progress, &mut |report| {
            losses.push(report.loss.to_bits());
            state = Some(FitState {
                contract: 7,
                round: 2,
                best: 0.1 + report.epoch as f64,
                anchors: vec![report.model.parameters.clone(), vec![0.5; report.model.parameters.len()]],
                progress: report.progress.clone(),
            });
            if report.epoch == stop {
                return Err(GxtbError::InvalidInput("stopped".into()));
            }
            Ok(())
        });
        let bits = done
            .is_ok()
            .then(|| model.parameters.iter().map(|v| v.to_bits()).collect());
        (state, bits, losses)
    }

    fn directory(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("gxtb-fit-state-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("directory");
        path
    }

    /// Stopped after any epoch and read back from its file, a fit ends with
    /// the bits of the whole one, and every epoch on the way has its loss. With
    /// and without the average of the weights, and with all classes or one.
    #[test]
    fn a_stopped_fit_goes_on_to_the_same_bits() {
        let set = synthetic();
        let work = directory("bits");
        let path = work.join("fit.state");
        for (average_decay, classes) in [
            (0.9, None),
            (0.0, None),
            (0.9, Some(vec!["shell_h_scale".to_string()])),
        ] {
            let options = FitOptions {
                epochs: 6,
                batch_rows: 2,
                learning_rate: 1.0e-2,
                average_decay,
                classes: classes.filter(|ids| small_model(3).predicts(&ids[0])),
                ..FitOptions::default()
            };
            let (_, whole, losses) = run(&set, &options, None, usize::MAX);
            let whole = whole.expect("whole fit");
            for stop in 1..=options.epochs {
                let (state, _, first) = run(&set, &options, None, stop);
                let state = state.expect("state");
                state.save(&path).expect("saved");
                let read = FitState::load(&path, 7).expect("read").expect("state");
                assert_eq!((read.round, read.best), (2, 0.1 + stop as f64));
                assert_eq!(read.anchors, state.anchors);
                let (_, again, rest) = run(&set, &options, Some(read.progress), usize::MAX);
                assert_eq!(again.expect("rest of the fit"), whole, "stopped after {stop}");
                assert_eq!([first, rest].concat(), losses, "stopped after {stop}");
            }
        }
        assert!(!work.join("fit.state.partial").exists());
        std::fs::remove_dir_all(work).expect("removed");
    }

    /// Nothing but the whole file of the same fit is taken.
    #[test]
    fn only_the_whole_file_of_the_same_fit_is_read() {
        let set = synthetic();
        let work = directory("refusals");
        let path = work.join("fit.state");
        assert_eq!(FitState::load(&path, 7).expect("no file"), None);
        let options = FitOptions {
            epochs: 2,
            ..FitOptions::default()
        };
        let state = run(&set, &options, None, 1).0.expect("state");
        state.save(&path).expect("saved");
        let message = |contract| FitState::load(&path, contract).expect_err("refused").to_string();
        assert!(message(8).contains("other data"), "{}", message(8));
        let bytes = std::fs::read(&path).expect("bytes");
        for cut in [0, 7, 8, 23, 24, bytes.len() / 2, bytes.len() - 8, bytes.len() - 1] {
            std::fs::write(&path, &bytes[..cut]).expect("cut");
            assert!(message(7).contains("not a whole"), "cut at {cut}: {}", message(7));
        }
        for place in [0, 8, 24, 40, 80, bytes.len() / 2, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[place] ^= 1;
            std::fs::write(&path, damaged).expect("damaged");
            assert!(message(7).contains("not a whole"), "byte {place}: {}", message(7));
        }
        // A state of other rows, of another model or from beyond the end.
        let mut fewer = synthetic();
        fewer.rows.pop();
        assert!(run(&fewer, &options, Some(state.progress.clone()), 9).1.is_none());
        let mut narrow = state.progress.clone();
        narrow.weights.pop();
        assert!(run(&set, &options, Some(narrow), 9).1.is_none());
        let mut late = state.progress;
        late.epoch = 3;
        assert!(run(&set, &options, Some(late), 9).1.is_none());
        std::fs::remove_dir_all(work).expect("removed");
    }

    /// Any change of the data changes the fingerprint.
    #[test]
    fn the_fingerprint_sees_every_part_of_the_data() {
        let base = synthetic();
        let changed: [fn(&mut FitSet); 8] = [
            |set| set.rows[0].reference += 1.0e-9,
            |set| set.rows[1].scale *= 1.0 + 1.0e-12,
            |set| set.rows[2].weight = 0.5,
            |set| set.rows[0].force = true,
            |set| set.rows[1].terms[0].1 = 3.0,
            |set| set.rows[1].terms[0].0 = 2,
            |set| set.rows[0].label.push('x'),
            |set| set.molecules.swap(0, 1),
        ];
        assert_eq!(base.fingerprint(), synthetic().fingerprint());
        for (k, change) in changed.into_iter().enumerate() {
            let mut set = synthetic();
            change(&mut set);
            assert_ne!(set.fingerprint(), base.fingerprint(), "change {k}");
        }
    }
}
