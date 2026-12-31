# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Reader for the subset of Rust that the checked functions are written in.

The proofs are about the text in `src/`. This module finds one function in one
source file and parses its body into plain tuples `(kind, ...)`. Anything
outside the subset raises `Unsupported`, so a construct that is not understood
stops the run and is never skipped.
"""

import re
from pathlib import Path


class Unsupported(Exception):
    """The source uses a construct this reader does not model."""


TOKEN = re.compile(
    r"""
      (?P<space>\s+|//[^\n]*)
    | (?P<string>b?"(?:[^"\\]|\\[\s\S])*")
    | (?P<char>b?'(?:[^'\\]|\\.)')
    | (?P<life>'[A-Za-z_]\w*)
    | (?P<number>0x[0-9A-Fa-f_]+(?:[ui](?:8|16|32|64|128|size))?
        |[0-9][0-9_]*(?:\.[0-9][0-9_]*|\.(?![.\w]))?(?:[eE][+-]?[0-9_]+)?
         (?:_?(?:[ui](?:8|16|32|64|128|size)|f64|f32))?)
    | (?P<ident>[A-Za-z_]\w*)
    | (?P<punct><<=|>>=|\.\.=|\.\.\.|::|->|=>|==|!=|<=|>=|&&|\|\||\+=|-=|\*=|/=|%=|\^=|&=|\|=|<<|>>|\.\.
        |[-+*/%^!&|=<>@.,;:\#$?~(){}\[\]])
    """,
    re.VERBOSE,
)


def squeeze(text):
    """The text without comments and white space, for exact comparisons."""
    return "".join(token.text for token in tokenize(text))


class Token:
    __slots__ = ("end", "kind", "start", "text")

    def __init__(self, kind, text, start, end):
        self.kind, self.text, self.start, self.end = kind, text, start, end

    def __repr__(self):
        return self.text


def tokenize(text):
    tokens, at = [], 0
    while at < len(text):
        if text.startswith("/*", at):
            depth, end = 1, at + 2
            while depth:
                opened, closed = text.find("/*", end), text.find("*/", end)
                if closed < 0:
                    raise Unsupported("unterminated block comment")
                if 0 <= opened < closed:
                    depth, end = depth + 1, opened + 2
                else:
                    depth, end = depth - 1, closed + 2
            at = end
            continue
        if text.startswith('r"', at) or text.startswith("r#", at):
            hashes = re.match(r'r(#*)"', text[at:])
            if hashes:
                end = text.index('"' + hashes.group(1), at + hashes.end())
                end += 1 + len(hashes.group(1))
                tokens.append(Token("string", text[at:end], at, end))
                at = end
                continue
        match = TOKEN.match(text, at)
        if not match:
            raise Unsupported(f"unreadable source at {text[at:at + 40]!r}")
        if match.lastgroup != "space":
            tokens.append(Token(match.lastgroup, match.group(), at, match.end()))
        at = match.end()
    return tokens


ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "^=", "&=", "|=", "<<=", ">>="}
BINARY = [
    ({"||"}, "bool"),
    ({"&&"}, "bool"),
    ({"==", "!=", "<", ">", "<=", ">="}, "compare"),
    ({"|"}, "arith"),
    ({"^"}, "arith"),
    ({"&"}, "arith"),
    ({"<<", ">>"}, "arith"),
    ({"+", "-"}, "arith"),
    ({"*", "/", "%"}, "arith"),
]


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.at = 0

    # -- token access ----------------------------------------------------
    def peek(self, offset=0):
        index = self.at + offset
        return self.tokens[index].text if index < len(self.tokens) else ""

    def kind(self):
        return self.tokens[self.at].kind if self.at < len(self.tokens) else ""

    def next(self):
        token = self.tokens[self.at]
        self.at += 1
        return token

    def accept(self, text):
        if self.peek() == text and self.kind() in ("punct", "ident"):
            self.at += 1
            return True
        return False

    def expect(self, text):
        if not self.accept(text):
            raise Unsupported(f"expected {text!r}, found {self.peek()!r}")

    def split(self, first):
        """Break a combined token such as `>>` or `&&` after its first sign."""
        token = self.tokens[self.at]
        if token.text != first and token.text.startswith(first):
            rest = Token("punct", token.text[1:], token.start + 1, token.end)
            head = Token("punct", first, token.start, token.start + 1)
            self.tokens[self.at : self.at + 1] = [head, rest]

    # -- types and patterns ----------------------------------------------
    def type(self):
        self.split("&")
        if self.accept("&"):
            if self.kind() == "life":
                self.next()
            self.accept("mut")
            return ("ref", self.type())
        if self.accept("("):
            parts = []
            while not self.accept(")"):
                parts.append(self.type())
                self.accept(",")
            return ("tuple", parts)
        if self.accept("["):
            inner = self.type()
            size = self.expression() if self.accept(";") else None
            self.expect("]")
            return ("array", inner, size)
        if self.peek() in ("dyn", "impl"):
            while self.peek() not in ("{", ")", ",", ""):
                self.next()
            return ("path", "impl", [])
        name = self.next().text
        arguments = []
        while True:
            if self.accept("::"):
                if self.peek() != "<":
                    name = self.next().text
                    continue
            if self.peek() == "<":
                arguments = self.generic_arguments()
                continue
            break
        return ("path", name, arguments)

    def generic_arguments(self):
        self.expect("<")
        out = []
        while True:
            self.split(">")
            if self.accept(">"):
                return out
            if self.kind() == "life":
                self.next()
            elif self.kind() == "number":
                out.append(self.primary(False))
            elif self.peek() == "{":
                out.append(self.block())
            else:
                out.append(self.type())
            self.accept(",")

    def pattern(self):
        self.accept("|")
        choices = [self.single_pattern()]
        while self.accept("|"):
            choices.append(self.single_pattern())
        return choices[0] if len(choices) == 1 else ("p_or", choices)

    def single_pattern(self):
        self.split("&")
        if self.accept("&"):
            self.accept("mut")
            return self.single_pattern()
        if self.accept("_"):
            return ("p_any",)
        if self.accept("("):
            parts = []
            while not self.accept(")"):
                parts.append(self.pattern())
                self.accept(",")
            return ("p_tuple", parts)
        if self.accept("["):
            parts = []
            while not self.accept("]"):
                parts.append(self.pattern())
                self.accept(",")
            return ("p_tuple", parts)
        if self.kind() == "number" or self.peek() == "-":
            negative = self.accept("-")
            value = self.primary(False)
            return ("p_literal", ("unary", "-", value) if negative else value)
        if self.peek() in ("true", "false"):
            return ("p_literal", self.primary(False))
        self.accept("ref")
        mutable = self.accept("mut")
        name = self.next().text
        while self.accept("::"):
            name += "::" + self.next().text
        if self.accept("("):
            parts = []
            while not self.accept(")"):
                parts.append(self.pattern())
                self.accept(",")
            return ("p_variant", name, parts)
        if "::" in name or (name[0].isupper() and not mutable):
            return ("p_variant", name, [])
        return ("p_name", name)

    # -- expressions -----------------------------------------------------
    def expression(self, struct=True):
        start = self.at
        if self.accept("return"):
            if self.peek() in (";", "}", ",", ")"):
                return ("return", None)
            return ("return", self.expression(struct))
        if self.accept("break"):
            return ("break",)
        if self.accept("continue"):
            return ("continue",)
        if self.peek() in ("|", "||", "move"):
            return self.closure()
        left = self.range(struct)
        if self.peek() in ASSIGN and self.kind() == "punct":
            operator = self.next().text
            return ("assign", operator, left, self.expression(struct), self.tokens[start].start)
        return left

    def closure(self):
        self.accept("move")
        parameters = []
        if not self.accept("||"):
            self.expect("|")
            while not self.accept("|"):
                pattern = self.single_pattern()
                if self.accept(":"):
                    pattern = ("p_typed", pattern, self.type())
                parameters.append(pattern)
                self.accept(",")
        if self.accept("->"):
            self.type()
        return ("closure", parameters, self.expression())

    def range(self, struct):
        if self.peek() in ("..", "..="):
            inclusive = self.next().text == "..="
            return ("range", None, self.range_end(struct), inclusive)
        left = self.binary(0, struct)
        if self.peek() in ("..", "..="):
            inclusive = self.next().text == "..="
            return ("range", left, self.range_end(struct), inclusive)
        return left

    def range_end(self, struct):
        if self.peek() in ("]", ")", "}", ",", ";") or (self.peek() == "{" and not struct):
            return None
        return self.binary(0, struct)

    def binary(self, level, struct):
        if level == len(BINARY):
            return self.cast(struct)
        operators, family = BINARY[level]
        left = self.binary(level + 1, struct)
        while self.kind() == "punct" and self.peek() in operators:
            token = self.next()
            right = self.binary(level + 1, struct)
            left = (family, token.text, left, right, token.start)
        return left

    def cast(self, struct):
        value = self.unary(struct)
        while self.peek() == "as":
            at = self.next().start
            value = ("cast", value, self.type(), at)
        return value

    def unary(self, struct):
        self.split("&")
        if self.kind() == "punct" and self.peek() in ("-", "!", "*", "&"):
            token = self.next()
            if token.text == "&":
                self.accept("mut")
                if self.peek() in ("|", "||", "move"):
                    return self.closure()
                return self.unary(struct)
            if token.text == "*":
                return self.unary(struct)
            return ("unary", token.text, self.unary(struct), token.start)
        return self.postfix(self.primary(struct), struct)

    def arguments(self, close):
        out = []
        while not self.accept(close):
            out.append(self.expression())
            if not self.accept(","):
                self.expect(close)
                break
        return out

    def postfix(self, value, struct):
        while True:
            if self.accept("?"):
                value = ("try", value)
            elif self.kind() == "punct" and self.peek() == "(":
                at = self.next().start
                value = ("call", value, self.arguments(")"), at)
            elif self.kind() == "punct" and self.peek() == "[":
                at = self.next().start
                value = ("index", value, self.expression(), at)
                self.expect("]")
            elif self.kind() == "punct" and self.peek() == ".":
                self.next()
                token = self.next()
                if token.kind == "number":
                    for part in token.text.split("."):
                        value = ("field", value, part)
                    continue
                turbofish = None
                if self.peek() == "::":
                    self.next()
                    turbofish = self.generic_arguments()
                if self.kind() == "punct" and self.accept("("):
                    value = ("method", value, token.text, self.arguments(")"), token.start, turbofish)
                else:
                    value = ("field", value, token.text)
            else:
                return value

    def primary(self, struct):
        kind = self.kind()
        if kind == "number":
            return self.number(self.next().text)
        if kind in ("string", "char"):
            return ("text", self.next().text)
        if self.peek() == "{":
            return self.block()
        if self.accept("("):
            parts, comma = [], False
            while not self.accept(")"):
                parts.append(self.expression())
                comma = self.accept(",")
            return parts[0] if len(parts) == 1 and not comma else ("tuple", parts)
        if self.accept("["):
            if self.accept("]"):
                return ("array", [])
            first = self.expression()
            if self.accept(";"):
                count = self.expression()
                self.expect("]")
                return ("repeat", first, count)
            self.accept(",")
            return ("array", [first] + self.arguments("]"))
        if kind != "ident":
            raise Unsupported(f"unexpected {self.peek()!r}")
        if self.accept("true"):
            return ("bool_literal", True)
        if self.accept("false"):
            return ("bool_literal", False)
        if self.accept("if"):
            return self.conditional()
        if self.accept("match"):
            subject = self.expression(struct=False)
            self.expect("{")
            arms = []
            while not self.accept("}"):
                pattern = self.pattern()
                guard = self.expression() if self.accept("if") else None
                self.expect("=>")
                arms.append((pattern, guard, self.expression()))
                self.accept(",")
            return ("match", subject, arms)
        if self.accept("while"):
            if self.peek() == "let":
                raise Unsupported("while let")
            condition = self.expression(struct=False)
            return ("while", condition, self.block())
        if self.accept("loop"):
            return ("while", ("bool_literal", True), self.block())
        if self.accept("for"):
            pattern = self.pattern()
            self.expect("in")
            subject = self.expression(struct=False)
            return ("for", pattern, subject, self.block())
        return self.path(struct)

    def conditional(self):
        clauses = []
        chain = self.has_let_chain()
        while True:
            if self.accept("let"):
                pattern = self.pattern()
                self.expect("=")
                clauses.append((pattern, self.binary(2, False)))
            else:
                clauses.append((None, self.binary(2 if chain else 0, False)))
            if not (chain and self.accept("&&")):
                break
        yes = self.block()
        no = None
        if self.accept("else"):
            no = self.conditional() if self.accept("if") else self.block()
        return ("if", clauses, yes, no)

    def has_let_chain(self):
        depth, at = 0, self.at
        while at < len(self.tokens):
            text = self.tokens[at].text
            if text in ("(", "["):
                depth += 1
            elif text in (")", "]"):
                depth -= 1
            elif text == "{" and depth == 0:
                return False
            elif text == "let":
                return True
            at += 1
        return False

    def path(self, struct):
        names = [self.next().text]
        at = self.tokens[self.at - 1].start
        generics = None
        if self.accept("!"):
            open_text = self.next().text
            close = {"(": ")", "[": "]", "{": "}"}[open_text]
            if names[0] == "vec" and open_text == "[":
                self.at -= 1
                return self.primary(struct)
            if names[0] == "matches":
                subject = self.expression()
                self.expect(",")
                pattern = self.pattern()
                self.accept(",")
                self.expect(close)
                return ("match", subject, [(pattern, None, ("bool_literal", True)),
                                           (("p_any",), None, ("bool_literal", False))])
            depth = 1
            while depth:
                text = self.next().text
                depth += (text == open_text) - (text == close)
            return ("macro", names[0], at)
        while self.accept("::"):
            if self.peek() == "<":
                generics = self.generic_arguments()
            else:
                names.append(self.next().text)
        if struct and self.peek() == "{" and names[-1][0].isupper():
            self.expect("{")
            fields, base = [], None
            while not self.accept("}"):
                if self.accept(".."):
                    base = self.expression()
                    continue
                name = self.next().text
                fields.append((name, self.expression() if self.accept(":") else ("path", [name], None, at)))
                self.accept(",")
            return ("struct", names[-1], fields, base)
        return ("path", names, generics, at)

    @staticmethod
    def number(text):
        plain = text.replace("_", "")
        suffix = re.search(r"([ui](?:8|16|32|64|128|size)|f64|f32)$", plain)
        if suffix and not plain.startswith("0x"):
            plain = plain[: suffix.start()]
        elif suffix:
            plain = plain[: suffix.start()] if suffix.group()[0] in "ui" else plain
        suffix = suffix.group() if suffix else None
        if suffix in ("f64", "f32") or (not plain.startswith("0x") and re.search(r"[.eE]", plain)):
            return ("float", plain)
        return ("integer", int(plain, 0), suffix)

    def block(self):
        self.expect("{")
        statements, tail = [], None
        while not self.accept("}"):
            if self.accept(";"):
                continue
            while self.peek() == "#":
                self.next()
                self.expect("[")
                depth = 1
                while depth:
                    text = self.next().text
                    depth += (text == "[") - (text == "]")
            if self.accept("let"):
                pattern = self.pattern()
                kind = self.type() if self.accept(":") else None
                value = self.expression() if self.accept("=") else None
                otherwise = self.block() if self.accept("else") else None
                self.expect(";")
                statements.append(("let", pattern, kind, value, otherwise))
                continue
            if self.peek() == "use":
                while self.next().text != ";":
                    pass
                continue
            if self.peek() == "const":
                self.next()
                name = self.next().text
                self.expect(":")
                kind = self.type()
                self.expect("=")
                statements.append(("let", ("p_name", name), kind, self.expression(), None))
                self.expect(";")
                continue
            block_like = self.peek() in ("if", "match", "for", "while", "loop", "{")
            if block_like:
                value = self.primary(True)
                if self.peek() == ".":
                    value = self.postfix(value, True)
                    block_like = False
            else:
                value = self.expression()
            if self.accept(";"):
                statements.append(("do", value))
            elif self.peek() == "}":
                tail = value
            elif block_like:
                statements.append(("do", value))
            else:
                raise Unsupported(f"expected ';', found {self.peek()!r}")
        return ("block", statements, tail)


class Function:
    """One function with its exact source text; the body is parsed on first use."""

    def __init__(self, source, name, start, end):
        self.source, self.name = source, name
        self.start, self.end = start, end
        self.text = source.code[start:end]
        self.parsed = None

    def _part(self, index):
        if self.parsed is None:
            self.parsed = self.source.parse(self.text)
        return self.parsed[index]

    parameters = property(lambda self: self._part(0))
    result = property(lambda self: self._part(1))
    body = property(lambda self: self._part(2))
    constants = property(lambda self: self._part(3))

    @property
    def line(self):
        return self.source.text.count("\n", 0, self.start) + 1


class Source:
    """One Rust file. `edits` replaces text before parsing (deliberate faults)."""

    def __init__(self, root, path, edits=()):
        self.path = path
        self.original = (Path(root) / path).read_text(encoding="utf-8")
        text = self.original
        for old, new in edits:
            if text.count(old) != 1:
                raise ValueError(f"{path}: the text to change occurs {text.count(old)} times: {old!r}")
            text = text.replace(old, new)
        self.text = text
        self.code = self._without_tests(text)
        self.functions = {}
        self.constants = {}

    @staticmethod
    def _without_tests(text):
        """Blank out `#[cfg(test)] mod` blocks; offsets stay valid."""
        out, at = [], 0
        for match in re.finditer(r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*\{", text):
            if match.start() < at:
                continue
            end = Source._block_end(text, match.end() - 1)
            out.append(text[at : match.start()])
            out.append(re.sub(r"[^\n]", " ", text[match.start() : end]))
            at = end
        out.append(text[at:])
        return "".join(out)

    @staticmethod
    def _block_end(text, brace):
        depth, at = 0, brace
        skip = re.compile(r'//[^\n]*|/\*.*?\*/|b?"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)\'|[{}]', re.DOTALL)
        while True:
            match = skip.search(text, at)
            if not match:
                raise Unsupported("unbalanced braces")
            if match.group() == "{":
                depth += 1
            elif match.group() == "}":
                depth -= 1
                if depth == 0:
                    return match.end()
            at = match.end()

    def function(self, name, within=None):
        key = (name, within)
        if key in self.functions:
            return self.functions[key]
        regions = [(0, len(self.code))]
        if within is not None:
            regions = []
            for match in re.finditer(re.escape(within) + r"(?!\w)[^;{]*\{", self.code):
                regions.append((match.start(), self._block_end(self.code, match.end() - 1)))
        hits = []
        for low, high in regions:
            for match in re.finditer(r"\bfn\s+" + re.escape(name) + r"\b", self.code[low:high]):
                hits.append(low + match.start())
        hits = sorted(set(hits))
        if len(hits) != 1:
            raise KeyError(f"{self.path}: `fn {name}` occurs {len(hits)} times"
                           + (f" in `{within}`" if within else ""))
        # Array types in a signature hold no braces, so the first one opens the body.
        brace = self.code.index("{", hits[0])
        found = Function(self, name, hits[0], self._block_end(self.code, brace))
        self.functions[key] = found
        return found

    @staticmethod
    def parse(text):
        parser = Parser(tokenize(text))
        parser.expect("fn")
        parser.next()
        constants = []
        if parser.peek() == "<":
            depth = 0
            while True:
                token = parser.next().text
                if token == "const":
                    constants.append(parser.peek())
                depth += token.count("<") - (token.count(">") if token in (">", ">>") else 0)
                if depth == 0:
                    break
        parser.expect("(")
        parameters = []
        while not parser.accept(")"):
            parser.split("&")
            parser.accept("&")
            if parser.kind() == "life":
                parser.next()
            mutable = parser.accept("mut")
            if parser.peek() == "self":
                parser.next()
                parameters.append((("p_name", "self"), ("path", "Self", [])))
            else:
                pattern = parser.pattern()
                parser.expect(":")
                parameters.append((pattern, parser.type()))
            del mutable
            parser.accept(",")
        result = parser.type() if parser.accept("->") else None
        while parser.peek() != "{":
            parser.next()
        return parameters, result, parser.block(), constants

    def constant(self, name):
        """The type, value expression and text of a `const` or `static` item, or `None`."""
        if name not in self.constants:
            self.constants[name] = self._constant(name)
        return self.constants[name]

    def _constant(self, name):
        match = re.search(r"\b(?:const|static)\s+" + re.escape(name) + r"\s*:", self.code)
        if not match:
            return None
        depth, at = 0, match.end()
        while True:
            ch = self.code[at]
            depth += (ch in "([{") - (ch in ")]}")
            if ch == ";" and depth == 0:
                break
            at += 1
        parser = Parser(tokenize(self.code[match.end() : at]))
        kind = parser.type()
        parser.expect("=")
        return kind, parser.expression(), self.code[match.start() : at + 1]


class Tree:
    """Cached access to the source files below one repository root."""

    def __init__(self, root, edits=None):
        self.root = Path(root)
        self.edits = edits or {}
        self.files = {}

    def __getitem__(self, path):
        if path not in self.files:
            self.files[path] = Source(self.root, path, self.edits.get(path, ()))
        return self.files[path]

    def changed(self, path, *edits):
        """The same tree with deliberate text changes in one file."""
        other = Tree(self.root, {**self.edits, path: tuple(self.edits.get(path, ())) + edits})
        other.files = {name: file for name, file in self.files.items() if name != path}
        return other
