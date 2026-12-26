"""Pack a GSUB table whose lookups share large rule tables.

Every subtable goes behind a 32-bit extension offset. Subtables that share data are laid out
together in blocks of up to 64 KB, so shared rules are written once per block. General purpose
packers have to discover this; here the compiler says which subtables belong together through
a `group` attribute.
"""
import struct

from fontTools.ttLib.tables import otConverters
from fontTools.ttLib.tables.otBase import OTTableWriter

LIMIT = 0xFFFF


class Ignore:
    """Stands in for the lookup header that fontTools fills in while compiling a subtable."""
    def setValue(self, value): pass


class Node:
    """A table: chunks of bytes and 16-bit links to other tables."""
    __slots__ = ("parts", "size", "weight")

    def __init__(self, parts):
        self.parts = parts
        self.size = sum(len(p) if isinstance(p, bytes) else 2 for p in parts)
        self.weight = self.size + sum(p.weight for p in parts if isinstance(p, Node))

    def links(self):
        return [p for p in self.parts if isinstance(p, Node)]


class Builder:
    def __init__(self, font):
        self.font, self.seen, self.interned = font, {}, {}

    def node(self, table):
        """otTables object -> Node. Shared objects are compiled once, equal tables merge."""
        if id(table) not in self.seen:
            write, builder = otConverters.Table.write, self
            def link(conv, writer, font, table_dict, value, repeatIndex=None):
                if value is None: conv.writeNullOffset(writer)
                else: writer.items.append(builder.node(value))
            otConverters.Table.write = link
            try:
                writer = OTTableWriter({"LookupType": Ignore()}, tableTag="GSUB"); table.compile(writer, self.font)
            finally: otConverters.Table.write = write
            self.seen[id(table)] = (table, self.freeze(writer.items))
        return self.seen[id(table)][1]

    def freeze(self, items):
        parts, run = [], b""
        for item in items:
            if isinstance(item, Node):
                if run: parts.append(run); run = b""
                parts.append(item)
            else: run += item.getCountData() if hasattr(item, "getCountData") else item
        if run: parts.append(run)
        key = tuple(p if isinstance(p, bytes) else id(p) for p in parts)
        return self.interned.setdefault(key, Node(parts))


def layout(roots):
    """Positions for every table under these roots, or None if some offset cannot reach."""
    level, order = list(dict.fromkeys(roots)), []
    depth = {n: 0 for n in level}
    while level:                                 # longest path from a root, so links point forward
        below = {}
        for n in level:
            for c in n.links(): depth[c] = depth[n] + 1; below[c] = None
        level = list(below)
    rows = {}
    for n in depth: rows.setdefault(depth[n], []).append(n)
    previous = rows[0]
    for d in sorted(rows):
        if d:   # children follow the order of their parents, heavy ones last
            nth = {}
            for i, p in enumerate(previous):
                for c in p.links(): nth.setdefault(c, i)
            rows[d].sort(key=lambda n: (n.weight > 4096, nth.get(n, 0)))
        order += rows[d]; previous = order
    at, pos = {}, 0
    for n in order: at[n] = pos; pos += n.size + n.size % 2
    if any(at[c] - at[n] > LIMIT for n in order for c in n.links()): return None
    return order, at, pos


def write(order, at, size):
    out = bytearray(size)
    for n in order:
        p = at[n]
        for part in n.parts:
            if isinstance(part, bytes): out[p:p + len(part)] = part; p += len(part)
            else: struct.pack_into(">H", out, p, at[part] - at[n]); p += 2
    return bytes(out)


def blocks(roots):
    """Split roots that share data into as few blocks as the offsets allow."""
    out, i = [], 0
    while i < len(roots):
        good, step = 1, 1
        assert layout(roots[i:i + 1]), "one subtable is too large for 16-bit offsets"
        while step:                              # gallop, then close in
            n = min(good + step, len(roots) - i)
            if n > good and layout(roots[i:i + n]): good = n; step *= 2
            else: step //= 2
        out.append(roots[i:i + good]); i += good
    return out


def pack(font):
    gsub = font["GSUB"].table; b = Builder(font)
    lookups = gsub.LookupList.Lookup
    subtables = [(lk, st) for lk in lookups for st in lk.SubTable]
    groups = {}
    for i, (_, st) in enumerate(subtables): groups.setdefault(getattr(st, "group", i), []).append(st)
    body, where = bytearray(), {}
    for roots in groups.values():
        nodes = [b.node(st) for st in roots]
        for part in blocks(nodes):
            order, at, size = layout(part); start = len(body)
            for st, n in zip(roots, nodes):
                if n in at and id(st) not in where: where[id(st)] = start + at[n]
            body += write(order, at, size)
    # Lookup list: headers first, then the 8-byte extension records, then the blocks.
    heads, pos = [], 2 + 2 * len(lookups)
    for lk in lookups:
        heads.append(pos); pos += 6 + 2 * len(lk.SubTable) + (2 if lk.LookupFlag & 0x10 else 0)
    assert heads[-1] <= LIMIT, "too many lookups"
    tail = pos; out = bytearray(struct.pack(f">H{len(lookups)}H", len(lookups), *heads)); records = bytearray()
    for lk, head in zip(lookups, heads):
        out += struct.pack(">HHH", 7, lk.LookupFlag, len(lk.SubTable))
        for st in lk.SubTable:
            here = tail + len(records); assert here - head <= LIMIT, "extension record out of reach"
            out += struct.pack(">H", here - head)
            records += struct.pack(">HHI", 1, st.LookupType, where[id(st)] + tail - here)   # block base added below
        if lk.LookupFlag & 0x10: out += struct.pack(">H", lk.MarkFilteringSet)
    for i in range(0, len(records), 8):
        struct.pack_into(">I", records, i + 4, struct.unpack_from(">I", records, i + 4)[0] + len(records))
    lists = []
    for table in (gsub.ScriptList, gsub.FeatureList):
        writer = OTTableWriter(tableTag="GSUB"); table.compile(writer, font); lists.append(writer.getAllData())
    at = [10, 10 + len(lists[0]), 10 + len(lists[0]) + len(lists[1])]
    return struct.pack(">HHHHH", 1, 0, *at) + b"".join(lists) + bytes(out + records) + bytes(body)
