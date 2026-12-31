# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Compare the evaluator with the Rust compiler.

The proofs are about what the evaluator makes of the source text. Here the
same text is compiled by rustc and both are run on the same arguments: the
evaluator with ordinary numbers in place of unknowns. Only module paths are
rewritten; function bodies and constants are copied unchanged.
"""

import math
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from .evaluate import NONE, Evaluator, Int, Real, Struct, Variant

INTEGERS = {"usize": (0, 9), "u8": (0, 104), "u16": (0, 65535), "u32": (0, 9), "u64": (0, 2**40), "i32": (-5, 9), "i64": (-9, 9)}

# The evaluator infers no types; in these files a shifted literal has the type of the word it meets.
WORDS = {"src/magnetic/mcd/molecular_curie.rs": "u16"}

PRELUDE = """
#![allow(warnings)]
use std::ops::*;
pub trait LhsOps<T>: Sized + Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T> {}
impl LhsOps<f64> for f64 {}
pub trait Scalar: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
    + Neg<Output = Self> + AddAssign + SubAssign + MulAssign + DivAssign
    + Add<f64, Output = Self> + Sub<f64, Output = Self> + Mul<f64, Output = Self> + Div<f64, Output = Self>
    + AddAssign<f64> + SubAssign<f64> + MulAssign<f64> {
    fn from_f64(v: f64) -> Self; fn value(self) -> f64; fn erf(self) -> Self; fn erfc(self) -> Self;
    fn max_f64(self, c: f64) -> Self; fn min_f64(self, c: f64) -> Self;
    fn exp(self) -> Self; fn ln(self) -> Self; fn ln_1p(self) -> Self; fn sqrt(self) -> Self; fn cbrt(self) -> Self;
    fn powi(self, n: i32) -> Self; fn powf(self, p: f64) -> Self; fn tanh(self) -> Self; fn abs(self) -> Self;
}
impl Scalar for f64 {
    fn from_f64(v: f64) -> f64 { v } fn value(self) -> f64 { self }
    fn erf(self) -> f64 { special::erf(self) } fn erfc(self) -> f64 { special::erfc(self) }
    fn max_f64(self, c: f64) -> f64 { f64::max(self, c) } fn min_f64(self, c: f64) -> f64 { f64::min(self, c) }
    fn exp(self) -> f64 { f64::exp(self) } fn ln(self) -> f64 { f64::ln(self) } fn ln_1p(self) -> f64 { f64::ln_1p(self) }
    fn sqrt(self) -> f64 { f64::sqrt(self) } fn cbrt(self) -> f64 { f64::cbrt(self) }
    fn powi(self, n: i32) -> f64 { f64::powi(self, n) } fn powf(self, p: f64) -> f64 { f64::powf(self, p) }
    fn tanh(self) -> f64 { f64::tanh(self) } fn abs(self) -> f64 { f64::abs(self) }
}
#[derive(Debug)] pub enum GxtbError { InvalidInput(String) }
pub type Result<T> = std::result::Result<T, GxtbError>;
pub fn env_parse_or(_: &str, default: f64) -> f64 { default }
pub fn env_value(_: &str) -> Option<String> { None }
"""


def simple(kind):
    """How to draw an argument of this type, or None."""
    if kind[0] == "path" and (kind[1] in ("f64", "T", "bool") or kind[1] in INTEGERS):
        return kind[1]
    if kind[0] == "array" and kind[2] is not None and kind[2][0] == "integer" and simple(kind[1]) in INTEGERS:
        return (simple(kind[1]), kind[2][1])
    return None


def listed(folder):
    """The free functions and constants of `proved-sources.txt`."""
    for line in (folder / "proved-sources.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            _, path, name, within, _ = line.split(" | ")
            if not within:
                yield path, name


class Crate:
    """The pasted functions with everything they call."""

    def __init__(self, tree, files):
        self.tree, self.files = tree, files
        self.modules = {}
        self.defined = {}
        self.uses = {}

    def owner(self, path, name):
        for candidate in [path] + self.files:
            if candidate not in self.defined:
                self.defined[candidate] = {
                    "const": set(re.findall(r"\b(?:const|static)\s+(\w+)\s*:", self.tree[candidate].code)),
                    "fn": set(re.findall(r"(?m)^(?:pub(?:\([^)]*\))? )?(?:const )?fn\s+(\w+)", self.tree[candidate].code)),
                    "struct": set(re.findall(r"\bstruct\s+(\w+)", self.tree[candidate].code)),
                }
            for kind, names in self.defined[candidate].items():
                if name in names:
                    return candidate, kind
        return None

    def add(self, path, name, kind="fn"):
        module = self.modules.setdefault(path, {})
        if name in module:
            return
        source = self.tree[path]
        if kind == "const":
            text = source.constant(name)[2]
        elif kind == "fn":
            text = source.function(name).text
        else:
            start = re.search(r"\bstruct " + re.escape(name) + r"\b", source.code)
            end = source._block_end(source.code, source.code.index("{", start.start()))
            text = "#[derive(Clone, Copy, Debug)] pub " + source.code[start.start():end]
        module[name] = text
        body = re.sub(r"//[^\n]*", "", text)
        for match in re.finditer(r"\b([A-Za-z_]\w*)\b", body):
            other = match.group(1)
            if other == name or other in ("env_parse_or", "env_value", "T", "Result", "GxtbError", "Scalar", "LhsOps"):
                continue
            called = body[match.end():].lstrip()[:3]
            wanted = other.isupper() and len(other) > 2 or called[:1] == "(" or called == "::<" or other[0].isupper()
            if not wanted or body[: match.start()].rstrip().endswith("."):
                continue
            found = self.owner(path, other)
            if found and found[0] != "src/formula/special.rs":
                self.add(found[0], other, found[1])
                if found[0] != path:
                    self.uses.setdefault(path, set()).add((found[0], other))

    def text(self):
        special = self.tree["src/formula/special.rs"].code
        out = [PRELUDE, "pub mod special {" + special + "}"]
        for path, items in self.modules.items():
            out.append(f"pub mod {label(path)} {{ use super::*; use super::special::*;")
            out += [f"use super::{label(other)}::{name};" for other, name in sorted(self.uses.get(path, ()))]
            for text in items.values():
                # Paths into other modules become plain names, which the imports above provide.
                text = re.sub(r"\b(?:crate|super|self)(?:::\w+)*::(\w+)", r"\1", text)
                out.append(re.sub(r"^(?=const fn|fn|const|static|struct)", "pub ", text.lstrip()).replace("\n    pub(crate) ", "\n    pub "))
            out.append("}")
        return "\n".join(out)


def label(path):
    return re.sub(r"\W", "_", path[4:-3])


def literal(value, kind):
    if isinstance(kind, tuple):
        return "[" + ", ".join(literal(item, kind[0]) for item in value) + "]"
    if kind in ("f64", "T"):
        return f"f64::from_bits(0x{struct.unpack('<Q', struct.pack('<d', value))[0]:016x})"
    return str(value).lower() if kind == "bool" else f"({value}{kind})"


def wrapped(value, kind):
    if isinstance(kind, tuple):
        return [Int(item, kind[0]) for item in value]
    if kind in ("f64", "T"):
        return Real(value)
    return value if kind == "bool" else Int(value, kind)


def draw(rng, kind):
    if isinstance(kind, tuple):
        return [draw(rng, kind[0]) for _ in range(kind[1])]
    if kind in ("f64", "T"):
        return rng.choice([rng.uniform(0.05, 3.0), rng.uniform(0.05, 3.0), rng.uniform(-3.0, 3.0), 10 ** rng.uniform(-6, 2), 0.0, 1.0])
    if kind == "bool":
        return rng.random() < 0.5
    return rng.randint(*INTEGERS[kind])


def flatten(value):
    """Numbers and markers of an evaluator value, in reading order."""
    if isinstance(value, (Real, Int)):
        return [value.value]
    if isinstance(value, bool):
        return [value]
    if isinstance(value, (list, tuple)):
        return [part for item in value for part in flatten(item)]
    if isinstance(value, Struct):
        return [part for item in value.fields.values() for part in flatten(item)]
    if value is NONE:
        return ["None"]
    if isinstance(value, Variant):
        return ["Err"] if value.name == "Err" else [value.name] + [part for item in value.items for part in flatten(item)]
    raise TypeError(type(value))


def parse(text):
    """The same list from the Rust debug output."""
    if text.startswith("Err"):
        return ["Err"]
    out = []
    for word in re.findall(r"-?(?:inf|NaN)\b|-?\d[\d.]*(?:e-?\d+)?|\b(?:None|Some|Ok|true|false)\b|\w+", re.sub(r"\w+:(?!:)", "", text)):
        if word in ("None", "Some", "Ok"):
            out.append(word)
        elif word in ("true", "false"):
            out.append(word == "true")
        elif re.match(r"-?\d", word) or word.lstrip("-") in ("inf", "NaN"):
            out.append(float(word) if re.search(r"[.en]|inf|NaN", word, re.IGNORECASE) else int(word))
    return out


def close(a, b, slack):
    if isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= slack * max(1.0, abs(a), abs(b))


def compare(tree, folder, samples=60, seed=1):
    """Differences, and the numbers of functions and calls compared."""
    names = sorted(set(listed(folder)))
    files = sorted({path for path, _ in names} | {"src/integrals/mod.rs", "src/formula/eeqbc_data.rs"})
    crate, chosen, skipped = Crate(tree, files), [], []
    for path, name in names:
        if name.startswith("const "):
            continue
        function = tree[path].function(name)
        kinds = [simple(kind) for _, kind in function.parameters]
        if None in kinds or path in ("src/formula/special.rs", "src/response/cubic_force.rs") or function.constants:
            skipped.append(f"{path}: {name}")
            continue
        crate.add(path, name)
        chosen.append((path, name, kinds, "-> impl Iterator" in function.text))
    rng, calls, main = random.Random(seed), [], []
    for path, name, kinds, listing in chosen:
        for _ in range(samples if kinds else 1):
            values = [draw(rng, kind) for kind in kinds]
            calls.append((path, name, kinds, values))
            call = f"{label(path)}::{name}({', '.join(map(literal, values, kinds))})" + ".collect::<Vec<_>>()" * listing
            main.append(f'show(|| format!("{{:?}}", {call}));')
    blocks = [main[i:i + 200] for i in range(0, len(main), 200)]
    text = crate.text() + "\nfn show(run: impl FnOnce() -> String + std::panic::UnwindSafe) {\n" \
        "    println!(\"{}\", std::panic::catch_unwind(run).unwrap_or(\"panic\".to_string()));\n}\n"
    text += "\n".join(f"fn part{i}() {{\n" + "\n".join(block) + "\n}" for i, block in enumerate(blocks))
    text += "\nfn main() {\n    std::panic::set_hook(Box::new(|_| {}));\n" + "\n".join(f"    part{i}();" for i in range(len(blocks))) + "\n}\n"
    with tempfile.TemporaryDirectory() as scratch:
        source, program = Path(scratch) / "compare.rs", Path(scratch) / "compare"
        source.write_text(text, encoding="utf-8")
        built = subprocess.run(["rustc", "--edition", "2024", "-C", "debug-assertions=on", "-C", "opt-level=0", "-o", str(program), str(source)],
                               capture_output=True, text=True)
        if built.returncode:
            raise RuntimeError("the pasted functions do not compile:\n" + built.stderr[:3000])
        lines = subprocess.run([str(program)], capture_output=True, text=True, check=True).stdout.splitlines()
    if len(lines) != len(calls):
        raise RuntimeError(f"{len(lines)} results for {len(calls)} calls")
    different, machines = [], {}
    for (path, name, kinds, values), line in zip(calls, lines):
        machine = machines.setdefault(WORDS.get(path), Evaluator(tree, search=files, exact=False, literal_kind=WORDS.get(path), overrides={
            "env_parse_or": lambda name, default: default, "env_value": lambda name: NONE}))
        found = machine.explore(lambda: machine.call_function(path, name, [wrapped(v, k) for v, k in zip(values, kinds)]))[0]
        broken = any(claim is False or str(claim) == "False" for _, _, claim, _ in found.obligations)
        left = "panic" if found.panicked or broken else flatten(found.value)
        right = "panic" if line == "panic" else parse(line)
        if left != right and (isinstance(left, str) or isinstance(right, str) or len(left) != len(right)
                              or not all(close(a, b, 1e-9) for a, b in zip(left, right))):
            different.append(f"{path}: {name}{tuple(values)}: evaluator {left}, rustc {right}")
    return different, len(chosen), len(calls), skipped
