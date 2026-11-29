# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Strict numeric readers. No upstream program or script is executed."""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path


def flatten(value):
    """Flatten explicitly ordered nested arrays, preserving binary64 values."""
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in flatten(child)]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"not a numerical value: {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite source parameter")
    return [value]


def read_json(upstream: Path, relative: str):
    return json.loads((upstream / relative).read_text(encoding="utf-8"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _numeric_ast(node):
    if isinstance(node, ast.Expression):
        return _numeric_ast(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_numeric_ast(x) for x in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _numeric_ast(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _numeric_ast(node.left), _numeric_ast(node.right)
        if not isinstance(left, (float, int)) or not isinstance(right, (float, int)):
            raise ValueError("only numeric arithmetic is supported")
        if isinstance(node.op, ast.Add): return left + right
        if isinstance(node.op, ast.Sub): return left - right
        if isinstance(node.op, ast.Mult): return left * right
        return left / right
    raise ValueError(f"unsupported Rust numeric expression: {ast.dump(node)}")


def read_rust_value(upstream: Path, relative: str, symbol: str):
    """Read one literal numeric const/static; reject Rust code and unresolved names.

    Supports nested literal arrays and numeric arithmetic. Source hashes are
    validated by the importer before this is used. Symbol matching is exact.
    """
    text = (upstream / relative).read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    matches = list(re.finditer(r"\b(?:const|static)\s+" + re.escape(symbol) + r"\s*:[^=]+?=\s*", text))
    if len(matches) != 1:
        raise ValueError(f"{relative}: expected one numeric symbol {symbol}, got {len(matches)}")
    start = matches[0].end()
    depth = 0
    end = None
    for i in range(start, len(text)):
        char = text[i]
        if char in "[({": depth += 1
        elif char in "])}": depth -= 1
        elif char == ";" and depth == 0:
            end = i
            break
    if end is None:
        raise ValueError(f"{relative}: unterminated {symbol}")
    expr = text[start:end].strip()
    expr = re.sub(r"(?<=\d)_(?:f64|f32|i32|u32|usize|i64|u64)\b", "", expr)
    expr = re.sub(r"(?<=\d)(?:f64|f32|i32|u32|usize|i64|u64)\b", "", expr)
    value = _numeric_ast(ast.parse(expr, mode="eval"))
    flatten(value)  # validate scalar types and finiteness, including nested arrays
    return value


def read_rust_array(upstream: Path, relative: str, symbol: str):
    value = read_rust_value(upstream, relative, symbol)
    if not isinstance(value, list):
        raise ValueError(f"{relative}::{symbol} is not an array")
    return value


def record(values, path: str, symbol: str, transform="identity; row-major flattening of explicit JSON/Rust nesting", kind="float64"):
    flat = flatten(values)
    if kind == "int32":
        if any(float(x) != int(x) or not -(2**31) <= int(x) < 2**31 for x in flat):
            raise ValueError(f"{symbol}: non-integral/out-of-range int32")
        flat = [int(x) for x in flat]
    elif kind == "float64":
        flat = [float(x) for x in flat]
    else:
        raise ValueError(f"unknown kind {kind}")
    return {"values": flat, "kind": kind, "sources": [{"path": path, "symbol": symbol}], "transform": transform}
