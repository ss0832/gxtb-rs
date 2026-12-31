# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read complete molecules from byte ranges of an HDF5 file (superblock 0).

SPICE-2.0.1.hdf5 is 37.5 GB. It was written one molecule after the other, so a
contiguous range holds the group of every molecule that lies inside it: the
local heap with the dataset names, the symbol table and the datasets. This
finds those groups and returns the datasets that are complete in the range.

The metadata and data of molecules of fewer than eight atoms share blocks that lie
elsewhere in the file. `Remote` follows the addresses instead of a range and finds
a molecule by its name in the symbol table of the file.
"""
import struct, zlib
import numpy as np

class Slice:
    def __init__(self, data, base):
        self.b, self.base = data, base
    def get(self, address, size):
        i = address - self.base
        if i < 0 or i + size > len(self.b): raise EOFError
        return self.b[i:i + size]
    def heap(self, address):
        h = self.get(address, 32)
        if h[:4] != b"HEAP": raise ValueError("heap")
        size, _, data = struct.unpack("<QQQ", h[8:32])
        return self.get(data, size)
    def snods(self, address):
        h = self.get(address, 24)
        if h[:4] != b"TREE" or h[4] != 0: raise ValueError("tree")
        level, n = h[5], struct.unpack("<H", h[6:8])[0]
        body = self.get(address + 24, 16 * n + 8)
        for i in range(n):
            child = struct.unpack("<Q", body[16 * i + 8:16 * i + 16])[0]
            if level: yield from self.snods(child)
            else: yield child
    def entries(self, tree, heap):
        names = self.heap(heap)
        for s in self.snods(tree):
            h = self.get(s, 8)
            if h[:4] != b"SNOD": raise ValueError("snod")
            n = struct.unpack("<H", h[6:8])[0]
            e = self.get(s + 8, 40 * n)
            for i in range(n):
                off, header = struct.unpack("<QQ", e[40 * i:40 * i + 16])
                yield names[off:names.index(b"\0", off)].decode(), header
    def messages(self, address):
        h = self.get(address, 16)
        if h[0] != 1: raise ValueError("object header")
        count, size = struct.unpack("<H", h[2:4])[0], struct.unpack("<I", h[8:12])[0]
        blocks, seen = [(address + 16, size)], 0
        while blocks and seen < count:
            start, size = blocks.pop(0); data = self.get(start, size); i = 0
            while i + 8 <= size and seen < count:
                kind, length = struct.unpack("<HH", data[i:i + 4]); body = data[i + 8:i + 8 + length]
                i += 8 + length; seen += 1
                if kind == 0x10: blocks.append(struct.unpack("<QQ", body[:16]))
                else: yield kind, body
    def attribute(self, body):
        version, name_n, type_n, space_n = body[0], *struct.unpack("<HHH", body[2:8])
        pad = (lambda n: (n + 7) // 8 * 8) if version == 1 else (lambda n: n)
        i = 8 + (version == 3); name = body[i:i + name_n].split(b"\0")[0].decode(); i += pad(name_n)
        kind = body[i] & 15; i += pad(type_n) + pad(space_n)
        return name, kind, bytes(body[i:])
    def dataset(self, address):
        shape = dtype = layout = None; filters, attributes = [], {}
        for kind, m in self.messages(address):
            if kind == 1:
                rank = m[1]; start = 8 if m[0] == 1 else 4
                shape = struct.unpack(f"<{rank}Q", m[start:start + 8 * rank])
            elif kind == 3:
                cls, size, signed = m[0] & 15, struct.unpack("<I", m[4:8])[0], m[1] & 8
                dtype = {0: f"<{'i' if signed else 'u'}{size}", 1: f"<f{size}", 3: f"S{size}"}.get(cls, ("vlen", size))
            elif kind == 8:
                if m[0] == 3: layout = (m[1], m[2:])
                else: raise ValueError(f"layout version {m[0]}")
            elif kind == 11:
                n, i = m[1], 8 if m[0] == 1 else 2
                for _ in range(n):
                    ident, ln, _, nv = struct.unpack("<HHHH", m[i:i + 8]); i += 8 + (ln + 7) // 8 * 8
                    filters.append(ident); i += 4 * nv + (4 if m[0] == 1 and nv % 2 else 0)
            elif kind == 12:
                name, k, raw = self.attribute(m); attributes[name] = raw
        if isinstance(dtype, tuple): return ("vlen", shape, layout), attributes
        cls, body = layout; dt = np.dtype(dtype); count = int(np.prod(shape)) if shape else 1
        if cls == 1:
            a, n = struct.unpack("<QQ", body[:16]); return np.frombuffer(self.get(a, count * dt.itemsize), dt).reshape(shape), attributes
        if cls == 0:
            n = struct.unpack("<H", body[:2])[0]; return np.frombuffer(body[2:2 + n], dt, count).reshape(shape), attributes
        rank = body[0]; tree = struct.unpack("<Q", body[1:9])[0]
        chunk = struct.unpack(f"<{rank}I", body[9:9 + 4 * rank])[:-1]
        out = np.empty(shape, dt)
        for size, offset, address in self.chunks(tree, rank):
            raw = self.get(address, size)
            for f in reversed(filters):
                if f == 1: raw = zlib.decompress(raw)
                elif f == 2: raw = np.frombuffer(raw, np.uint8).reshape(dt.itemsize, -1).T.tobytes()
                else: raise ValueError(f"filter {f}")
            part = np.frombuffer(raw, dt).reshape(chunk)
            where = tuple(slice(o, min(o + c, s)) for o, c, s in zip(offset, chunk, shape))
            out[where] = part[tuple(slice(0, w.stop - w.start) for w in where)]
        return out, attributes
    def chunks(self, address, rank):
        h = self.get(address, 24); level, n = h[5], struct.unpack("<H", h[6:8])[0]; key = 8 + 8 * rank
        body = self.get(address + 24, (key + 8) * n)
        for i in range(n):
            k = body[(key + 8) * i:(key + 8) * (i + 1)]
            size = struct.unpack("<I", k[:4])[0]; offset = struct.unpack(f"<{rank}Q", k[8:key])[:-1]; child = struct.unpack("<Q", k[key:])[0]
            if level: yield from self.chunks(child, rank)
            else: yield size, offset, child
    def vlen_strings(self, spec):
        _, shape, (cls, body) = spec
        a = struct.unpack("<Q", body[:8])[0] if cls == 1 else None
        n = int(np.prod(shape)) if shape else 1
        out = []
        for i in range(n):
            raw = self.get(a + 16 * i, 16); length, heap, index = struct.unpack("<IQI", raw)
            h = self.get(heap, 16)
            if h[:4] != b"GCOL": raise ValueError("gcol")
            data = self.get(heap, struct.unpack("<Q", h[8:16])[0]); j = 16
            while j + 16 <= len(data):
                ident, size = struct.unpack("<H", data[j:j + 2])[0], struct.unpack("<Q", data[j + 8:j + 16])[0]
                if ident == index: out.append(data[j + 16:j + 16 + length].decode()); break
                if ident == 0: break
                j += 16 + (size + 7) // 8 * 8
        return out
    def groups(self):
        """Every group in the range whose names include `atomic_numbers`."""
        heaps, i = {}, self.b.find(b"HEAP")
        while i >= 0:
            try:
                names = self.heap(i + self.base)
                if b"atomic_numbers" in names:
                    # The space behind the last name is free, and its content is of no use.
                    free = struct.unpack("<Q", self.b[i + 16:i + 24])[0]
                    heaps[names[:free] if free < len(names) else names] = i + self.base
            except (EOFError, ValueError): pass
            i = self.b.find(b"HEAP", i + 1)
        # Molecules with the same names have the same list, so one heap reads the trees of all.
        # Pairing a tree with "its" heap by distance gave a small molecule the tree of its
        # neighbour, and hid every molecule of fewer than eight atoms.
        # Two sets of names meet where a data set with other fields begins. HDF5 sorts the
        # members of a group by name: only the right list gives every name once, in order.
        if not heaps: raise ValueError("no molecule in the range")
        i = self.b.find(b"TREE\0")
        while i >= 0:
            for names, heap in heaps.items():
                try: entries = list(self.entries(i + self.base, heap))
                except (EOFError, ValueError, UnicodeDecodeError): continue
                if [n.encode() for n, _ in entries] == sorted(filter(None, names.split(b"\0"))):
                    yield i + self.base, dict(entries)
                    break
            i = self.b.find(b"TREE\0", i + 1)


class Remote(Slice):
    """The whole file behind `fetch(start, size)`, read in pages of half a megabyte as they are needed."""
    PAGE, RUN = 1 << 19, 32
    def __init__(self, fetch):
        self.fetch, self.pages, self.base = fetch, {}, 0
    def get(self, address, size):
        first, last = address // self.PAGE, (address + size - 1) // self.PAGE
        missing = [k for k in range(first, last + 1) if k not in self.pages]
        for start in range(missing[0], missing[-1] + 1, self.RUN) if missing else ():
            n = min(self.RUN, missing[-1] + 1 - start)
            data = self.fetch(start * self.PAGE, n * self.PAGE)
            for k in range(n): self.pages[start + k] = data[k * self.PAGE:(k + 1) * self.PAGE]
        data, offset = b"".join(self.pages[k] for k in range(first, last + 1)), address - first * self.PAGE
        if offset + size > len(data): raise EOFError
        return data[offset:offset + size]
    def root(self):
        """The tree and the names of the root group: {offset: name}."""
        tree, heap = struct.unpack("<QQ", self.get(80, 16))
        text, names, i = self.heap(heap), {}, 8
        while i < len(text):
            j = text.find(b"\0", i)
            if j < 0: break
            if j > i: names[i] = text[i:j]
            i = (j // 8 + 1) * 8
        return tree, text, names
    def find(self, name, tree, text):
        """The datasets of the root group's member `name`, by bisection of its tree."""
        at = lambda offset: text[offset:text.index(b"\0", offset)]
        while True:
            head = self.get(tree, 8)
            n = struct.unpack("<H", head[6:8])[0]
            if head[:4] == b"SNOD":
                entries = self.get(tree + 8, 40 * n)
                for i in range(n):
                    offset, header = struct.unpack("<QQ", entries[40 * i:40 * i + 16])
                    if at(offset) == name:
                        table = next(m for kind, m in self.messages(header) if kind == 0x11)
                        return dict(self.entries(*struct.unpack("<QQ", table[:16])))
                raise KeyError(name)
            keys = struct.unpack(f"<{2 * n + 1}Q", self.get(tree + 24, 16 * n + 8))
            child = [keys[2 * i + 1] for i in range(n) if at(keys[2 * i]) < name <= at(keys[2 * i + 2])]
            if not child: raise KeyError(name)
            tree = child[0]
