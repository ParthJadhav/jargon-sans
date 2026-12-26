"""Compile the network of build/net.py into OpenType tables. Everything lives in `calt`.

   1  cells     every word and stop gets a row of helper glyphs in front: H S G K T w
                H one memory at a time, S G K the three counters, T which word it is, w a wall
   2  words     T learns which word follows
   3  finder    per memory: one lookup runs it along the text, one adds it to the counters
   4  spans     counters above zero become states: begin, inside, outside, and up to 20 words before a beginning
   5  namer     per area, then per topic: one lookup runs its score along these words, one opens its topics or terms
                per term: the same lookup runs its score along the span and updates the best at its end
   6  answer    the best term travels back to the start of the span
   7  sweep     the letters of the span lose their shape and width, the words of the term are drawn in front of them

Shapers look at the next two glyphs a rule may see before they try any rule. The wall right behind
T is there to be the second one; without it they would search through the letters every time.

Letters must never be merged or removed while the network runs: browsers would lose track of
which glyph belongs to which character, and wrap lines and place the cursor wrongly.

A memory reads the word in its own row and hands its new value to the next row: a nested lookup
may change a glyph just after the matched ones.
"""
from collections import Counter, defaultdict
import string

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.otlLib import builder as otl
from fontTools.ttLib.tables import otTables as ot

from .face import Face, IGNORE_BASE
from .net import AFTER, AFTERWARDS, BEFORE, BEFOREHAND, FAINT, IMPERATIVES, KEEPS, KINDS, LOOSE, MANY, PREFIX_LIMIT, SENSITIVITY, SPAN, STEP, SURE, TAIL, THE, TOP, form, step
from .vocab import ENDS, STOP

BATCH = 14
SETTLED = 8                      # words after a term that make it final
WEIGHTS = range(-14, 18)         # what one word can add to a term
JUMP = 31                        # what one lookup can add to a counter


class Compiler(Face):
    def __init__(self, source, vocab, net, terms, family):
        self.vocab, self.net, self.terms = vocab, net, terms
        super().__init__(source, family); self.glyphs()

    # ------------------------------------------------------------ glyphs
    def glyphs(self):
        self.known = set(self.font.getGlyphOrder())
        self.base_order = list(self.font.getGlyphOrder()); self.taken = set(self.base_order); c = self.cmap
        self.lower = {ch: c[ord(ch)] for ch in string.ascii_lowercase}
        self.upper = {ch: c[ord(ch.upper())] for ch in string.ascii_lowercase}
        self.digits = [c[ord(d)] for d in string.digits]
        self.letters = [*self.lower.values(), *self.upper.values(), *self.digits]
        self.wordchars = sorted({g for u, g in c.items() if chr(u).isalnum()} | set(self.digits))
        self.quotes = [c[0x27], c[0x2019]]
        self.words = {w: i for i, g in enumerate(self.vocab.groups) if i > 4 for w in g}
        many = lambda n, name: [self.add(name.format(i), True) for i in range(n)]
        self.seed = {ch: self.add(f"tok.{ch}", True) for ch in string.ascii_lowercase + "0"}
        self.pair = {a + b: self.add(f"tok.{a}{b}", True) for a in string.ascii_lowercase for b in string.ascii_lowercase}
        crowd = defaultdict(set)
        for w in self.words:
            if w[:2].isalpha() and len(w) > 1: crowd[w[:2]].add(w)
        self.triple = {pre + w[2]: self.add(f"tok.{pre}{w[2]}", True) for pre, ws in sorted(crowd.items()) if len(ws) > 24
                       for w in sorted(ws) if w[2:3].isalpha()}
        self.T = ["%end", *many(len(self.vocab) - 1, "@{}")]                  # @0 is token 1, unknown
        self.add("%end", True)
        self.stop, self.end = self.T[2], self.T[3]                               # T[i] is the glyph of token i
        self.S, self.G, self.K = (many(2 * SPAN + 2, x + "{}") for x in ("%S", "%G", "%K"))
        self.H = many(2 * STEP + 1, "%H{}"); self.C = many(len(KEEPS) * (2 * STEP + 1), "%C{}"); self.D = many(2 * JUMP + 2, "%D{}")
        self.word_kind = many(self.net.f["mix"].shape[1], "%kind{}")
        self.R, self.Z, self.L = (many(TOP + 1, x + "{}") for x in ("%R", "%Z", "%L"))
        self.open, self.half, self.live = (many(len(SURE), x + "{}") for x in ("%B", "%M", "%A")); self.rest = self.add("%r", True)      # one per step of "how sure"
        self.P = self.add("%P", True); self.out = self.add("%out", True); self.go = self.add("%go", True); self.halt = self.add("%halt", True)
        self.kinds = [k + c for k in KINDS for c in ("", ".C")]
        self.inside, self.dead = self.add("%in", True), self.add("%dead", True)
        self.first, self.running, self.faint, self.dim = ({k: self.add(f"%{x}.{k}", True) for k in self.kinds} for x in ("first", "running", "faint", "dim"))       # a start, one where a description may be going on, and faint ones
        self.after = many(AFTERWARDS, "%a{}")
        self.before = [many(BEFOREHAND, f"%b{j}." + "{}") for j in range(len(SURE))]                                       # they also carry how sure the finder is
        self.none = self.add("%none", True); self.fresh = many(BATCH, "%new{}"); self.gap = self.add("%gap", True); self.void = self.add("%void", True); self.wall = self.add("%w", True); self.last = self.add("%last", True); self.hook = self.add("%hook", True); self.far = self.add("%far", True); self.cut = self.add("%cut", True); self.blank = self.add("%copy", True)
        self.copies = {g: self.add("c." + g, True) for g in dict.fromkeys(c[u] for u in [*range(0x21, 0x7F), 0x2018, 0x2019, 0x201C, 0x201D] if u in c)}
        self.best = many(len(self.terms), "%t{}"); self.base = int(len(self.terms) ** .5) + 1      # an answer as two digits, and the slots they are carried to
        self.high, self.low, self.slots = many(self.base, "%h{}"), many(self.base, "%l{}"), many(2, "%slot{}"); self.got = [many(self.base, f"%got{k}." + "{}") for k in (0, 1)]

    def row(self, t, h=None):
        zero = SPAN + 1; b = [int(x) for x in self.net.f["bias"]]
        return [self.H[STEP], self.S[zero + b[0]], self.G[zero + b[1]], self.K[zero + b[2]], t]

    # ------------------------------------------------------------- build
    def compile(self, *, notes=True):
        self.prepare_terms()
        self.order = {g: i for i, g in enumerate(self.base_order + self.new)}
        self.covs, self.classdefs = {}, {}
        self.tokens = self.T
        self.stage = {}
        for name in ("seed", "words", "finder", "spans", "namer", "draw"): self.stage[name] = len(self.lookups); getattr(self, "lookup_" + name)()

        if notes:
            # Apply the annotation lookups in their original order alongside calt.
            # Only the internal reader needs replacement glyphs for span detection.
            self.features["calt"] = sorted(self.features["calt"] + self.features.pop("ss13"))
            self.features.pop("ss12")
        self.finish(); return self.font

    def prepare_terms(self):
        self.said = {}                                   # kind -> glyph per term
        for kind in KINDS:
            for cap in ("", ".C"):
                self.said[kind + cap] = [self.add(f"s.{kind}{cap}.{i}", True) for i in range(len(self.terms))]
        self.spelled = {}
        for kind in KINDS:
            for g, h, t in zip(self.said[kind], self.said[kind + ".C"], self.terms):
                x = form(t, kind); self.spelled[g] = x; self.spelled[h] = x[0].upper() + x[1:]
        self.notes = {self.add(f"note.{i}", True): t.name for i, t in enumerate(self.terms)}
        for s in ("x.run", "x.first", "x.join"): self.add(s)
        chars = sorted({ch for text in self.spelled.values() for ch in text})
        self.ink = {ch: self.add(self.cmap[ord(ch)] + ".hl") for ch in chars}
        self.ink_of = {self.cmap[ord(ch)]: n for ch, n in self.ink.items()}
        src = lambda w: instantiateVariableFont(TTFont(self.source_path), {"wght": w})["hmtx"].metrics
        self.adv = {w: src(w) for w in (100, 400, self.MID, 900)}
        c = self.cmap; self.joined = [(c[ord(a)], c[ord(b)]) for a, b in ("ff", "fi", "fl", "tt")]
        self.wide = {g: tuple(self.adv[w][g][0] for w in self.adv) for g in self.note_letters()}
        self.wide |= {(a, b): tuple(x + y for x, y in zip(self.wide[a], self.wide[b])) for a, b in self.joined}
        sizes = {w: i for i, w in enumerate(sorted(set(self.wide.values())))}
        self.ul = {w: self.add(f"ul.{i}", True) for w, i in sizes.items()}

    # ----------------------------------------------------------- helpers
    def cdef(self, mapping):
        key = frozenset(mapping.items())
        if key not in self.classdefs: self.classdefs[key] = self.classdef(mapping)
        return self.classdefs[key]

    def chain2(self, first, inp, ahead, rules, back=None, group=None):
        """rules: {first class: [(back classes, input classes after the first, ahead classes, actions)]}"""
        st = ot.ChainContextSubst(); st.Format = 2; st.Coverage = self.cov(first)
        st.BacktrackClassDef, st.InputClassDef, st.LookAheadClassDef = self.cdef(back or {}), self.cdef(inp), self.cdef(ahead)
        st.ChainSubClassSet = self.sets2(rules); st.ChainSubClassSetCount = len(st.ChainSubClassSet)
        if group: st.group = group
        return st

    def sets2(self, rules, large=False):
        """large: for many rules next to a large class table. HarfRust would search that table once per rule while it
        loads the font, unless a rule looks at no second glyph. So the first rule is one that looks behind and never matches."""
        if isinstance(rules, list): return rules                                  # made before, shared
        if large: at = min(c for c in rules if rules[c]); rules = rules | {at: [((99,), [], [], []), *rules[at]]}
        out = []
        for c in range(max(rules) + 1):
            if not rules.get(c): out.append(None); continue
            rs = ot.ChainSubClassSet(); rs.ChainSubClassRule = []
            for b, i, a, actions in rules[c]:
                r = ot.ChainSubClassRule(); r.Backtrack, r.Input, r.LookAhead = list(b), list(i), list(a)
                r.BacktrackGlyphCount, r.InputGlyphCount, r.LookAheadGlyphCount = len(b), len(i) + 1, len(a)
                r.SubstLookupRecord = [self.record(*x) for x in actions]; r.SubstCount = len(actions); rs.ChainSubClassRule.append(r)
            rs.ChainSubClassRuleCount = len(rs.ChainSubClassRule); out.append(rs)
        return out

    # ------------------------------------------------------------- cells
    def lookup_seed(self):
        """A row in front of every word and stop, and one after the last glyph."""
        seeds = {}
        for ch in string.ascii_lowercase:
            for g in (self.lower[ch], self.upper[ch]): seeds[g] = [*self.row(self.seed[ch]), g]
        for g in self.digits: seeds[g] = [*self.row(self.T[4]), g]
        insert = self.multiple(seeds, feature=None)
        stops = sorted({self.cmap[ord(c)] for c in STOP if ord(c) in self.cmap})
        every = [g for g in self.base_order]
        self.push([self.chain3([], [every], [every], []),
                   self.chain3([], [every], [], [(0, self.multiple({g: [g, *self.row(self.T[0])] for g in every}, feature=None))])])
        enders = sorted(self.cmap[ord(c)] for c in ENDS)
        self.push([self.chain3([], [enders], [[self.cmap[0x20], self.H[STEP]]], [(0, self.multiple({g: [*self.row(self.end), g] for g in enders}, feature=None))]),
                   self.chain3([], [stops], [], [(0, self.multiple({g: [*self.row(self.stop), g] for g in stops}, feature=None))]),
                   self.chain3([self.wordchars], [self.letters], [], []),
                   self.chain3([self.quotes, self.wordchars], [self.letters], [], []),
                   self.chain3([], [self.letters], [], [(0, insert)])])
        ids = {ch: i + 1 for i, ch in enumerate(string.ascii_lowercase)}
        letters = {g: ids[ch] for ch in ids for g in (self.lower[ch], self.upper[ch])}
        second = {b: self.single({self.seed[a]: self.pair[a + b] for a in ids}, feature=None) for b in ids}
        self.push([self.context2([self.seed[a]], self.classdef(letters | {self.seed[a]: 27}),
                                 self.class_sets([((27, ids[a], ids[b]), [(0, second[b])]) for b in ids])) for a in ids])
        crowded = sorted({t[:2] for t in self.triple})
        third = {c: self.single({self.pair[t[:2]]: g for t, g in self.triple.items() if t[2] == c}, feature=None)
                 for c in ids if any(t[2] == c for t in self.triple)}
        cls = {self.pair[pre]: 27 + i for i, pre in enumerate(crowded)}
        rules = [((27 + crowded.index(t[:2]), *(ids[ch] for ch in t)), [(0, third[t[2]])]) for t in sorted(self.triple)]
        self.push([self.context2(list(cls), self.classdef(letters | cls), self.class_sets(rules))])

    def lookup_words(self):
        prefix = lambda w: w[:3] if w[:3] in self.triple else w[:2] if w[1:2].isalpha() else w[0]
        token = self.seed | self.pair | self.triple
        slots, actions, shelf = defaultdict(int), {}, []           # one lookup rewrites a different token for every prefix
        for w, i in sorted(self.words.items()):
            key = (prefix(w), i)
            if key in actions: continue
            k = slots[prefix(w)]; slots[prefix(w)] += 1; actions[key] = k
            if k == len(shelf): shelf.append({})
            shelf[k][token[prefix(w)]] = self.T[i]
        shelf = [self.single(m, feature=None) for m in shelf]; actions = {key: shelf[k] for key, k in actions.items()}
        signs = string.ascii_lowercase + string.digits; ids = {ch: i + 1 for i, ch in enumerate(signs)}; classes = {}
        for ch in signs:
            if ch.isalpha(): classes[self.lower[ch]] = classes[self.upper[ch]] = ids[ch]
            else: classes[self.digits[int(ch)]] = ids[ch]
        ids["'"] = len(ids) + 1
        for q in self.quotes: classes[q] = ids["'"]
        ahead = {g: 1 for g in self.wordchars}; by = defaultdict(list)
        for w in sorted(self.words, key=lambda w: (-len(w), w)): by[prefix(w)].append(w)      # longest first
        chunks = [[]]
        for pre in sorted(by):
            if sum(len(by[q]) for q in chunks[-1]) > 500: chunks.append([])
            chunks[-1].append(pre)
        subtables = []
        for chunk in chunks:
            first = {pre: len(ids) + 1 + i for i, pre in enumerate(chunk)}; rules = {}
            for pre in chunk:
                rules[first[pre]] = [x for w in by[pre] for x in (((), [ids[c] for c in w], [1], []),
                                     ((), [ids[c] for c in w], [], [(0, actions[(pre, self.words[w])])]))]
            subtables.append(self.chain2([token[p] for p in chunk], classes | {token[p]: c for p, c in first.items()}, ahead, rules))
        self.push(subtables)
        self.single({g: self.T[1] for g in token.values()}); self.multiple({g: [g, self.wall] for g in self.T})

    # ------------------------------------------------------------ finder
    def lookup_finder(self):
        f, T = self.net.f, self.T; V = len(T); see = dict(flag=IGNORE_BASE); memory = [*self.H, *T]
        self.move = {}                                             # (family, by) -> lookup that adds
        def add(reg, d):
            key = (reg[0], d)
            if key not in self.move: self.move[key] = self.single({g: reg[max(0, min(len(reg) - 1, i + d))] for i, g in enumerate(reg)}, feature=None)
            return self.move[key]
        put = [self.single({g: h for g in [*self.H, *self.C]}, feature=None) for h in self.H]
        nxt = [self.push([self.chain3([], [T, self.H], [], [(1, p)])], feature=None, filter_set=memory, **see) for p in put]; near = [*memory, self.wall]
        n = 2 * STEP + 1; code = lambda k, a: 1 + n * k + a + STEP
        table = {s + 1: [((), [code(k, a) + 100], [], [(1, nxt[step(k, a, s - STEP) + STEP])]) for k in range(len(KEEPS)) for a in range(-STEP, STEP + 1)] for s in range(n)}
        table = self.sets2(table, large=True)
        level = {h: i + 1 for i, h in enumerate(self.H)}; many = Counter(int(k) + 1 for k in f["kind"])
        kinds = {T[w]: int(k) + 1 for w, k in enumerate(f["kind"]) if w}; counters = {g: j + 100 for j, reg in enumerate((self.S, self.G, self.K)) for g in reg}
        # Put the kind next to H so each rule can reject other kinds before
        # stepping through the three counters. The final sentinel has no kind.
        self.push([self.chain2([self.H[STEP]], {self.H[STEP]: 1}, kinds, self.sets2({1: [
            ((), [], [k], [(0, self.multiple({self.H[STEP]: [self.H[STEP], self.word_kind[k - 1]]}, feature=None))])
            for k in sorted(many, key=many.get, reverse=True)]}, large=True))],
            filter_set=[self.H[STEP], *T], **see)
        kind_ids = {g: k + 1 for k, g in enumerate(self.word_kind)}
        def mix(m):
            """What this memory says about a word of this kind, onto the three counters."""
            rules = {}
            for s in range(n):
                for k in sorted(set(kinds.values()), key=lambda k: -many[k]):
                    acts = [(j + 2, add(reg, int(d))) for j, (reg, d) in enumerate(zip((self.S, self.G, self.K), f["mix"][m, k - 1, s])) if d]
                    if acts: rules.setdefault(s + 1, []).append(((), [k, 100, 101, 102], [], acts))
            if rules: self.push([self.chain2(self.H, level | counters | kind_ids, {}, self.sets2(rules, large=True), group="mix")])
        heads = f["fore_add"].shape[1]
        for m in range(heads):
            words = {T[w]: code(int(f["fore_keep"][w, m]), int(f["fore_add"][w, m])) + 100 for w in range(1, V)}
            cls = level | words
            self.push([self.chain2(self.H, cls, {}, table, group="fore")], filter_set=near, **see)
            mix(m)
        load = [self.single({g: c for g in [*self.H, *self.C]}, feature=None) for c in self.C]; zero = put[STEP]
        fill = self.sets2({1: [((), [], [i + 2], [(0, l)]) for i, l in enumerate(load)] + [((), [], [1], [(0, zero)])]}, large=True); any_h = {h: 1 for h in [*self.H, *self.C]}
        back = {}
        for s in range(n):
            st = ot.ReverseChainSingleSubst(); st.Format = 1; st.Coverage = self.cov(self.C); st.BacktrackCoverage, st.BacktrackGlyphCount = [], 0
            st.LookAheadCoverage, st.LookAheadGlyphCount = [self.cov([self.H[s]])], 1
            st.Substitute = [self.H[step(i // n, i % n - STEP, s - STEP) + STEP] for i in range(len(self.C))]; st.GlyphCount = len(self.C); st.group = "back"; back[s] = st
        for m in range(f["back_add"].shape[1]):
            cls = {T[w]: code(int(f["back_keep"][w, m]), int(f["back_add"][w, m])) + 1 for w in range(1, V)} | {T[0]: 1}
            self.push([self.chain2([*self.H, *self.C], any_h, cls, fill, group="fill")], filter_set=[*self.H, *self.C, *T, self.wall], **see)
            self.push([back[int(s)] for s in f["often"][m]], filter_set=[*self.H, *self.C], **see)      # the levels it has most often first
            mix(heads + m)
        self.multiple({g: [] for g in self.word_kind})
        # Words nearby.
        for j, o in enumerate(f["window"]):
            for k, reg in enumerate((self.S, self.G, self.K)):
                d = f["near"][j, 1:, k]; cls = {T[w + 1]: int(d[w]) + JUMP + 1 for w in range(V - 1) if d[w] and not (o < 0 and T[w + 1] == self.end)}
                if not cls: continue
                some = sorted(set(cls.values())); any_r = {g: 1 for g in reg}
                if o <= 0:
                    # From the word itself, reaching for the counter -o rows on.
                    if o == 0: self.push([self.chain2(reg, any_r, cls, {1: [((), [], [c], [(0, add(reg, c - JUMP - 1))]) for c in some]})], filter_set=[*reg, *T], **see)
                    else:
                        rules = {}
                        for c in some:
                            reach = self.push([self.chain3([], [T] + [T] * (-o - 1) + [reg], [], [(-o, add(reg, c - JUMP - 1))])] if o == -1 else
                                              [self.chain3([], [T, reg, [t for t in T if t != self.end], reg][: 2 * -o], [], [(2 * -o - 1, add(reg, c - JUMP - 1))])], feature=None, filter_set=[*reg, *T], **see)
                            rules[c] = [((), [], [], [(0, reach)])]
                        self.push([self.chain2(list(cls), cls, {}, rules)], filter_set=T, **see)
                else:
                    # Bring the word's number to its own row, pass it left o times, then add.
                    # The end of a sentence hands on nothing it was given.
                    carry = self.carry(some); mark = {self.D[c]: c for c in some} | {self.D[0]: 99, self.end: 98}
                    self.push([self.chain2([*self.H, *self.C, *self.D], {g: 1 for g in [*self.H, *self.C, *self.D]}, cls | {t: 99 for t in T if t not in cls},
                                           {1: [((), [], [c], [(0, carry[c])]) for c in [*some, 99]]})], filter_set=[*self.H, *self.C, *self.D, *T, self.wall], **see)
                    for _ in range(o):
                        self.push([self.chain2(self.D, {g: 1 for g in self.D}, mark, {1: [((), [], [98], [(0, carry[99])]), *(((), [], [c], [(0, carry[c])]) for c in [*some, 99])]}),
                                   self.chain3([], [self.D], [], [(0, carry[99])])], filter_set=[*self.D, self.end], **see)
                    self.push([self.chain2(reg, any_r, {}, {1: [((c,), [], [], [(0, add(reg, c - JUMP - 1))]) for c in some]}, back=mark)], filter_set=[*reg, *self.D], **see)
        self.single({g: self.P for g in [*self.H, *self.C, *self.D]})                             # the memories are done: their glyph becomes the state of the word

    def carry(self, kinds):
        every = [*self.H, *self.C, *self.D]; self.carries = getattr(self, "carries", {})
        for c in [*kinds, 99]:
            if c not in self.carries: self.carries[c] = self.single({g: self.D[0 if c == 99 else c] for g in every}, feature=None)
        return self.carries

    # ------------------------------------------------------------- spans
    def lookup_spans(self):
        yes, no = lambda reg: reg[SPAN + 2:], lambda reg: reg[:SPAN + 2]; almost = self.S[SPAN + 2 - FAINT:SPAN + 2]; T, W = self.T, self.words; tok = lambda ws: sorted({T[W[w]] for w in ws if w in W}) or [T[1]]
        S, G, K = self.S, self.G, self.K; caps = list(self.upper.values()); one = lambda g: self.single({self.P: g}, feature=None); first, inside = self.first, self.inside; any_ = lambda x: list(x.values())
        rows = []
        for start, sure, on in ((self.running, yes(S), yes(G)), (first, yes(S), no(G)), (self.dim, almost, yes(G)), (self.faint, almost, no(G))):
            for cap, seen in ((".C", [[self.wall], caps]), ("", [])):               # H S G K T w letter
                rows += [self.chain3([], [[self.P]], [sure, on, yes(K), T, *seen], [(0, one(start["do" + cap]))]),
                         self.chain3([], [[self.P]], [sure, on, K, tok(MANY), *seen], [(0, one(start["plural" + cap]))]),
                         self.chain3([], [[self.P]], [sure, on, K, tok(THE), *seen], [(0, one(start["the" + cap]))]),
                         self.chain3([], [[self.P]], [sure, on, K, T, *seen], [(0, one(start["a" + cap]))])]
        self.push([self.chain3([], [[self.P]], [S, G, K, [T[0]]], [(0, one(self.out))]), self.chain3([], [[self.P]], [S, G, K, [self.end]], [(0, one(self.halt))]), *rows,
                   self.chain3([], [[self.P]], [S, yes(G)], [(0, one(self.go))]), self.chain3([], [[self.P]], [], [(0, one(self.out))])])
        idle = [self.go, self.out, *any_(self.dim), *any_(self.faint)]; states = [*any_(first), inside, *any_(self.running), *idle, self.dead, self.halt]; see = dict(flag=IGNORE_BASE)
        def run(goes, starts):
            """What goes on belongs to the description before it, otherwise it may start one."""
            self.push([self.chain3([[*any_(first), inside]], [goes], [], [(0, self.single({g: inside for g in goes}, feature=None))]),
                       self.chain3([], [starts], [], [(0, self.single({x[k]: first[k] for x in (self.running, self.dim, self.faint) for k in self.kinds if x[k] in starts}, feature=None))])], filter_set=states, **see)
        run([self.go, *any_(self.running), *any_(self.dim)], any_(self.running)); lone = self.single({g: self.out for g in any_(first)}, feature=None)
        self.push([self.chain3([], [any_(first)], [[*any_(first), *idle, self.halt]], [(0, lone)])], filter_set=states, **see)
        # Faint starts count in sentences without anything better: what stands in the others is marked, forwards and backwards.
        self.push([self.chain3([[*any_(first), inside, self.dead]], [idle], [], [(0, self.single({g: self.dead for g in idle}, feature=None))])], filter_set=states, **see)
        st = ot.ReverseChainSingleSubst(); st.Format = 1; st.Coverage = self.cov(idle); st.BacktrackCoverage, st.BacktrackGlyphCount = [], 0
        st.LookAheadCoverage, st.LookAheadGlyphCount = [self.cov([*any_(first), self.dead])], 1; st.Substitute = [self.dead] * len(idle); st.GlyphCount = len(idle); self.push([st], filter_set=states, **see)
        run([self.go, *any_(self.dim)], [*any_(self.dim), *any_(self.faint)]); self.single({g: self.out for g in (self.go, self.dead)}); states = [*any_(first), inside, self.out, self.halt]
        # "a message that goes away[, and] make the game...": what joins it to the rest is not part of a span.
        loose = [self.stop, *tok(LOOSE)]; ending = [*any_(first), self.out, self.halt]; let_go = self.single({inside: self.out}, feature=None)
        for _ in range(3): self.push([self.chain3([], [[inside]], [loose, ending], [(0, let_go)])], filter_set=[*states, *T], **see)
        # A description of one word is no description.
        self.push([self.chain3([], [any_(first)], [ending], [(0, lone)])], filter_set=states, **see)
        # "add a [small thing that...]": the article is there already. "it should [do this]": it should have the thing. The swaps for an action are tried in turn.
        for old, ways in (("a", [((BEFORE,), "bare")]), ("do", AFTER)):
            old = [first[old + c] for c in ("", ".C")]
            self.push([self.chain3([tok(ws) for ws in back], [old], [], [(0, self.single({g: first[new + c] for g, c in zip(old, ("", ".C"))}, feature=None))]) for back, new in ways], filter_set=[*T, *old], **see)
        self.multiple({g: [] for g in [*G, *K]})
        # Where a span ends, a mark. A few more words are read, up to the next stop or span.
        ins, after = [*first.values(), inside], self.after; ends = [*first.values(), self.out, self.halt]; words = [g for g in T if g not in (T[0], self.stop, self.end)]
        insert = lambda tail: [(0, self.multiple({g: [*tail, g] for g in ends}, feature=None))]
        self.push([self.chain3([ins], [ends], [], insert([self.gap]))], flag=IGNORE_BASE, filter_set=states)
        self.push([self.chain3([T, [after[k - 1]] if k else ins], [[self.out]], [words], [(0, self.single({self.out: g}, feature=None))]) for k, g in enumerate(after)], flag=IGNORE_BASE, filter_set=[*states, *after, *T])
        # Where the reading stops, the final score and the best term will stand.
        states += after; self.push([self.chain3([[*ins, *after]], [ends], [], insert([self.Z[0], self.L[int(self.net.n["need"])], self.none]))], flag=IGNORE_BASE, filter_set=states)
        # The words before it help to name it: count back from its start, taking along how sure the finder is.
        levels = [[s for i, s in enumerate(S) if low < i - SPAN - 1 <= high] for low, high in zip(SURE, [*SURE[1:], SPAN])]; back = []; flat = [g for row in self.before for g in row]
        for level, row in zip(levels, self.before):
            for k, g in enumerate(row):
                st = ot.ReverseChainSingleSubst(); st.Format = 1; st.Coverage = self.cov([self.out]); st.BacktrackCoverage, st.BacktrackGlyphCount = [], 0
                st.LookAheadCoverage = [self.cov([row[k - 1]])] if k else [self.cov(first.values()), self.cov(level)]; st.LookAheadGlyphCount = len(st.LookAheadCoverage); st.Substitute = [g]; st.GlyphCount = 1; back.append(st)
        # Only the counters of a beginning may be seen on the way back.
        quiet, drop = self.single({s: self.rest for s in S}, feature=None), self.multiple({self.rest: []}, feature=None); begin = [self.single({s: o for s in [*S, self.rest]}, feature=None) for o in self.open]
        self.push([self.chain3([], [[self.out, self.halt, inside, *after], S], [], [(1, quiet)])], flag=IGNORE_BASE, filter_set=[*states, *S])
        states += flat; self.push(back, flag=IGNORE_BASE, filter_set=[*states, *S]); behind = [[self.rest, *self.open], flat]     # the row before is one of these words too
        self.push([self.chain3([], [[self.out, self.halt], [self.rest]], [], [(1, drop)]), self.chain3(behind, [first.values(), S], [], [(1, quiet)]), self.chain3(behind, [flat, [self.rest]], [], []),
                   *(self.chain3([], [row, [self.rest]], [], [(1, b)]) for row, b in zip(self.before, begin)), *(self.chain3([], [first.values(), level], [], [(1, b)]) for level, b in zip(levels, begin))],
                  flag=IGNORE_BASE, filter_set=[*states, *S, self.rest, *self.open])
        # The scores still read the complete span. Move only the marker
        # that controls where drawing begins if an instruction follows a stop.
        move = self.single({inside: first["do"]}, feature=None)
        self.push([self.chain3([], [any_(first), T] + [[inside], T] * (i - 2) + [[inside], [self.stop], [inside]],
                               [tok(IMPERATIVES), [inside]], [(0, lone), (2 * i, move)])
                   for i in range(2, PREFIX_LIMIT + 1)], filter_set=[*states, *T], **see)
        # Leave "when ..." visible after the action. A gap limits the
        # sweep and the underline without removing evidence from the namer.
        exclude = set(loose + tok(("even", "only")))
        trigger = self.multiple({inside: [self.gap, inside]}, feature=None)
        self.push([self.chain3([[w for w in T if w not in exclude], [inside], T, [inside], T, ins],
                               [[inside]], [tok(("when",)), [inside]], [(0, trigger)])],
                  filter_set=[*states, *T], **see)
        self.multiple({g: [] for g in [inside, *after, *flat, self.out, self.halt]})      # less to step over from here on

        # Is there much text behind this span? See "unsafe" in lookup_draw.
        self.push([self.chain3([], [[self.gap]], [[g for g in T if g != T[0]]] * SETTLED, [(0, self.single({self.gap: self.far}, feature=None))])], filter_set=[self.gap, *T], **see)
        # Words that say nothing about any term leave, and every score gets by with fewer steps. The first row of a sentence stays: lookup_draw needs it.
        n = self.net.n; silent = [T[w] for w in range(1, len(T)) if T[w] != self.end and not (n["weight"][w].any() or n["gate"][w].any() or n["wide"][w].any())]
        if silent:
            gone = self.multiple({g: [] for g in [self.void, *silent, self.wall]}, feature=None)
            self.push([self.chain3([[self.end]], [[self.rest], silent], [], []), self.chain3([], [[self.rest], silent], [], [(0, self.single({self.rest: self.void}, feature=None))])], filter_set=[self.rest, *T], **see)
            self.push([self.chain3([], [[self.void], silent, [self.wall]], [], [(2, gone), (1, gone), (0, gone)])], filter_set=[self.void, *silent, self.wall], **see)

    # ------------------------------------------------------------- namer
    def lookup_namer(self):
        """One wave per score: it starts at the glyph that opens a span, sits on one row at a time, ends in front of the row after."""
        n, T = self.net.n, self.T; R, Z, L, rest, need = self.R, self.Z, self.L, self.rest, int(self.net.n["need"]); see = dict(flag=IGNORE_BASE)
        # Each description starts with a minimum score to beat. Optional
        # stylistic sets move just this minimum, before any scores are read.
        for tag, offset in SENSITIVITY.items():
            self.single({L[need]: L[need + offset]}, feature=tag)
        need += min(SENSITIVITY.values())
        ways = [*self.open, *self.half, *self.live]; seen = [*R, rest, *Z, *ways, *T]
        put = [self.single({**{rest: R[i]}, **{g: Z[i] for g in Z}}, feature=None) for i in range(TOP + 1)]; quiet = self.single({g: rest for g in R}, feature=None)
        nxt = [self.push([self.chain3([], [R, T, [rest, *Z]], [], [(0, quiet), (2, p)]), self.chain3([], [ways, T, [rest, *Z]], [], [(2, p)])],
                         feature=None, filter_set=seen, **see) for p in put]
        off = 1 - WEIGHTS[0]; table = {}
        for s in range(TOP + 1): table[s + 1] = [((), [], [w + off], [(0, nxt[max(0, min(TOP, s + w))])]) for w in sorted(WEIGHTS, key=abs)]
        table = self.sets2({s: [((), [], [0 if a == [off] else a[0]], x) for _, _, a, x in rules] for s, rules in table.items()}, large=True); marks = {**{g: i + 1 for i, g in enumerate(L)}, **{g: i + 1 for i, g in enumerate(Z)}}
        # The running score reaches Z in this same pass. Compare it to L
        # there, saving a full scan of the text for every dictionary entry.
        # Group identical comparisons by slot so the packer can reuse them.
        def wave(starts, weight, bias, more, k=None):
            tables = [self.chain2([*R, *starts], {g: j + 1 for j, g in enumerate(R)} | {g: max(0, min(TOP, int(bias) + int(d))) + 1 for g, d in zip(starts, more)},
                                   {T[w]: int(weight[w]) + off for w in range(1, len(T)) if weight[w]}, table, group="score")]
            if k is not None: tables.append(self.chain2(Z[need + 1:], marks, {}, beat[k], group=("beat", k)))
            self.push(tables, filter_set=[*seen, self.wall, *L, *nots], **see)
        nots = [self.none, *self.fresh, *self.best]; put_l = [self.single({g: L[i] for g in L}, feature=None) for i in range(TOP + 1)]; beat = []
        for k in range(BATCH):
            new = self.single({g: self.fresh[k] for g in nots}, feature=None)
            beat.append(self.sets2({z + 1: [((), [b + 1, 100], [], [(1, put_l[z]), (2, new)]) for b in range(need, z)] for z in range(need + 1, TOP + 1)}, large=True))
        marks |= {g: 100 for g in nots}
        def wake(start, then, bar):
            """Descriptions whose score beats the bar are read by what comes next."""
            self.push([self.chain3([], [start], [Z[bar + 1:]], [(0, self.single(dict(zip(start, then)), feature=None))])], filter_set=[*start, *Z], **see); self.single({g: Z[0] for g in Z[1:]})
        for area, inside in enumerate(n["areas"]):
            wave(self.open, n["wide"][:, area], n["wide_bias"][area], n["wide_sure"]); wake(self.open, self.half, int(n["wide_bar"]))
            for c in inside:
                wave(self.half, n["gate"][:, c], n["gate_bias"][c], n["gate_sure"]); wake(self.half, self.live, int(n["bar"])); members = n["topics"][c]
                for j, i in enumerate(members):
                    k = j % BATCH
                    wave(self.live, n["weight"][:, i], n["bias"][i], n["sure"], k)
                    if k == BATCH - 1 or j == len(members) - 1: self.single({self.fresh[x]: self.best[members[j - k + x]] for x in range(k + 1)})
                self.single({**dict(zip(self.live, self.half)), **{g: Z[0] for g in Z[1:]}})
            self.single(dict(zip(self.half, self.open)))

    # -------------------------------------------------------------- draw
    def lookup_draw(self):
        T = self.T; heads = [*self.first.values()]; answers = [self.none, *self.best]; IB = dict(flag=IGNORE_BASE)
        # A mark in front of every sentence but the first.
        self.push([self.chain3([[self.end]], [T[1:]], [], [(0, self.single({g: self.cut for g in T[1:]}, feature=None))])], filter_set=[*T, self.cut], **IB)
        # A mark behind the last letter of a span: quotes, dashes and spaces after it stay.
        self.multiple({g: [] for g in [*self.R, self.rest, *self.Z, *self.L, *T, self.wall, *self.open, *self.half, *self.live]})
        some = [g for g in self.base_order if g in set(self.wordchars)]; other = [g for g in self.base_order if g not in set(self.wordchars) and g != ".notdef"]
        place = self.multiple({g: [g, self.last] for g in some}, feature=None)
        self.push([self.chain3([], [some], [other] * n + [[self.gap, self.far]], [(0, place)]) for n in range(TAIL + 1)])
        # The term has to stand where the span starts, or browsers count the swept letters to the word before and wrap lines in
        # the middle of a term. So the answer is carried back to two slots there, digit by digit. They come from the second letter.
        anything = [g for g in self.base_order if g != ".notdef"]; seconds = [anything[i:i + 400] for i in range(0, len(anything), 400)]
        self.multiple({g: [g, *self.slots] for g in heads}, feature="ss13")                          # a note stands above the first letter, and nothing is swept
        slots = [(part, self.multiple({g: [*self.slots, self.hook, g] for g in part}, feature=None)) for part in seconds]
        self.push([self.chain3([], [heads, *mark, anything, part], [], [(2 + len(mark), x)]) for mark in ([], [[self.cut]]) for part, x in slots])
        self.push([self.chain3([], [[self.hook]], [[self.far]], []), self.chain3([[self.cut]], [[self.hook]], [], []),
                   self.chain3([], [[self.hook]], [], [(0, self.multiple({self.hook: []}, feature=None))])], filter_set=[self.hook, self.gap, self.far, self.cut, *heads], **IB)
        self.multiple({g: [] for g in (self.gap, self.far)})
        code = {g: (i // self.base, i % self.base) for i, g in enumerate([*self.best, self.none])}
        self.multiple({g: [self.high[a], self.low[b]] for g, (a, b) in code.items()})
        for slot, digits, got in zip(self.slots, (self.high, self.low), self.got):
            rules = [((), [i + 2], [], [(0, self.single({slot: got[i]}, feature=None))]) for i in range(self.base)]
            self.push([self.chain2([slot], {slot: 1, **{g: i + 2 for i, g in enumerate(digits)}}, {}, {1: rules})], filter_set=[slot, *digits], **IB)
        self.push([otl.buildLigatureSubstSubtable({(self.got[0][a], self.got[1][b]): g for g, (a, b) in code.items()})])
        self.multiple({g: [] for g in [*self.high, *self.low]})
        # Said twice, named once. And without a mark there is nothing to sweep.
        number = {g: i + 1 for i, g in enumerate(self.best)}; never = self.single({g: self.none for g in self.best}, feature=None)
        self.push([self.chain2(self.best, number, {}, {i: [((i,), [], [], [(0, never)])] for i in number.values()}, back=number)], filter_set=[*self.best, self.cut], **IB)
        self.push([self.chain3([], [self.best], [[self.last]], []), self.chain3([], [self.best], [], [(0, never)])], filter_set=[*heads, *answers, self.last], **IB)
        # No term scored enough: the text stays.
        said = {k: self.single({b: s for b, s in zip(self.best, self.said[k])}, feature=None) for k in self.kinds}
        self.push([self.chain3([[self.first[k]]], [self.best], [], [(0, said[k])]) for k in self.kinds], filter_set=[*heads, *self.best], **IB)
        self.multiple({g: [] for g in [*heads, self.none]})
        starts = [g for gs in self.said.values() for g in gs]
        notes = [*self.notes]; self.single({s: notes[i] for gs in self.said.values() for i, s in enumerate(gs)}, feature="ss13")
        letters = [g for g in dict.fromkeys(self.note_letters())]
        run_i = self.multiple({g: [g, self.ul[self.wide[g]]] for g in letters}, feature=None); opened = [*notes, *self.ul.values()]
        self.push([self.chain3([opened], [letters], [], [(0, run_i)])], feature="ss13", filter_set=[*opened, self.last])
        fix = []
        for a, b in self.joined:
            one, two = self.ul[self.wide[b]], self.ul[self.wide[a, b]]
            fix.append(self.chain3([[b], [self.ul[self.wide[a]]], [a]], [[one]], [], [(0, self.single({one: two}, feature=None))]))
        self.push(fix, feature="ss13")
        # The swept letters stay as glyphs without width behind the term. Chrome gives a letter without a glyph the position where
        # the glyph before it begins, so it would think they still fit on a line that the term does not fit on, and break in between.
        self.push([self.chain3([], [anything], [starts], [(0, self.single({g: "x.first" for g in anything}, feature=None))])])
        self.push([self.chain3([[*starts, "x.run"]], [anything], [], [(0, self.single({g: "x.run" for g in anything}, feature=None))])], filter_set=[*starts, self.last])
        # Shapers mark every letter a rule has looked at as unsafe to cut the text at, here all of them. From the second line on,
        # Chrome then reads each line on its own and does not measure it again: where a term is not found without its context,
        # the letters run out of the box. If a term may be cut at its start, Chrome keeps it. The mark goes away when glyphs of
        # different letters merge: the first letter and a hook from the second one do, around the term. Nothing may look at the
        # glyphs in context after this. Chrome also starts at the last such place when somebody types, so a term gets the mark only
        # when enough words follow it that the ones being typed cannot change it. Sentences do not depend on each other, so the
        # text may always be cut in front of one. There it is a copy of the first letter that the merging goes around.
        for part in seconds: self.push([self.chain3([], [[self.cut], self.copies, part], [], [(2, self.multiple({g: [self.blank, self.hook, g] for g in part}, feature=None))])])
        first = self.single({g: "x.first" for g in self.copies}, feature=None); number = {g: i + 1 for i, g in enumerate(self.copies)}
        self.push([self.chain2(self.copies, number | {self.blank: 200}, {}, {number[g]: [((), [200], [], [(1, self.single({self.blank: x}, feature=None)), (0, first)])] for g, x in self.copies.items()})])
        self.push([otl.buildLigatureSubstSubtable({("x.first", self.hook): "x.join"})], filter_set=[self.hook]); self.multiple({"x.join": [], **{x: [g] for g, x in self.copies.items()}})
        self.multiple({s: [self.cmap[ord(c)] for c in t] for s, t in self.spelled.items()}, feature="ss12")
        self.multiple({s: [self.ink[c] for c in t] for s, t in self.spelled.items()})
        keep = set(starts) | set(self.ul.values()) | set(notes)
        self.multiple({g: [] for g in self.marks if g not in keep})

    def stops(self): return [".notdef"]                            # nothing is a wall here: the network sees the stops
