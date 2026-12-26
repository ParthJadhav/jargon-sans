"""Letters, colours, notes and tables: everything about the font file that has nothing to do with reading."""
from collections import defaultdict

from fontTools.colorLib.builder import ColorPaletteType, buildCOLR, buildCPAL
from fontTools.otlLib import builder as otl
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from fontTools.ttLib.tables.TupleVariation import TupleVariation

from .pack import pack

IGNORE_BASE, FILTER = 0x2, 0x10
CONSONANT_EXCEPTIONS = ("one-", "uni", "us", "uuid", "url", "utm")  # "a one-shot"
VOWEL_EXCEPTIONS = ("mvp", "llm", "n+1", "sql", "hour", "html", "faq", "rss", "mcp", "ssh", "sdk", "x-ray", "npc", "html")


def starts_with_vowel(text):
    t = text.lower()
    if t.startswith(VOWEL_EXCEPTIONS): return True
    if t.startswith(CONSONANT_EXCEPTIONS): return False
    return t[0] in "aeiou"


def coverage(glyphs, order):
    c = ot.Coverage(); c.glyphs = sorted(set(glyphs), key=order.__getitem__); return c


class Face:
    LIGHT = [(0x0A, 0x5C, 0xFF)]
    DARK = [(0x7A, 0xA7, 0xFF)]
    NOTE_SCALE, NOTE_RISE = 0.56, 830
    MID = 400 + 0.802001953125 * 500           # Geist's middle master
    MASTERS = [({"wght": (-1.0, -1.0, 0.0)}, 100), ({"wght": (0.0, 0.802001953125, 1.0)}, MID),
               ({"wght": (0.802001953125, 1.0, 1.0)}, 900)]

    def __init__(self, source, family):
        self.source_path = source; self.font = TTFont(source, recalcTimestamp=False); self.family = family
        for tag in ("gvar", "glyf", "HVAR", "GDEF", "GPOS", "GSUB", "post", "hmtx"): self.font[tag]
        self.cmap = self.font.getBestCmap(); self.lookups, self.features = [], defaultdict(list)
        self.new, self.marks, self.filter_sets, self.filter_ids = [], [], [], {}

    def add(self, name, mark=False):
        assert name not in self.taken, f"{name} is already a letter"
        if name not in self.known:
            self.known.add(name); self.new.append(name)
            if mark: self.marks.append(name)
        return name

    def push(self, subtables, feature="calt", flag=0, filter_set=None):
        """Append a lookup. feature=None means it is only called by other lookups."""
        lk = ot.Lookup()
        lk.LookupFlag = flag
        if filter_set is not None:
            key = frozenset(filter_set)
            if key not in self.filter_ids:
                self.filter_ids[key] = len(self.filter_sets); self.filter_sets.append(key)
            lk.LookupFlag |= FILTER; lk.MarkFilteringSet = self.filter_ids[key]
        lk.SubTable = subtables; lk.SubTableCount = len(subtables)
        lk.LookupType = subtables[0].LookupType
        index = len(self.lookups); self.lookups.append(lk)
        if feature: self.features[feature].append(index)
        return index

    def single(self, mapping, **kw):
        return self.push([otl.buildSingleSubstSubtable(mapping)], **kw)

    def multiple(self, mapping, **kw):
        items = list(mapping.items())            # in pieces that fit 16-bit offsets
        return self.push([otl.buildMultipleSubstSubtable(dict(items[i:i + 400])) for i in range(0, len(items), 400)], **kw)

    def chain3(self, back, inp, ahead, actions):
        st = ot.ChainContextSubst(); st.Format = 3
        st.BacktrackCoverage = [self.cov(x) for x in back]; st.BacktrackGlyphCount = len(back)
        st.InputCoverage = [self.cov(x) for x in inp]; st.InputGlyphCount = len(inp)
        st.LookAheadCoverage = [self.cov(x) for x in ahead]; st.LookAheadGlyphCount = len(ahead)
        st.SubstLookupRecord = [self.record(*a) for a in actions]; st.SubstCount = len(actions)
        return st

    def record(self, pos, lookup):
        r = ot.SubstLookupRecord(); r.SequenceIndex, r.LookupListIndex = pos, lookup; return r

    def cov(self, glyphs):
        key = frozenset(glyphs)
        assert key, "empty coverage"
        if key not in self.covs:
            c = ot.Coverage(); c.glyphs = sorted(key, key=self.rank); self.covs[key] = c
        return self.covs[key]

    def rank(self, g):
        return self.order[g]

    def classdef(self, mapping):
        cd = ot.ClassDef(); cd.classDefs = mapping; return cd

    def class_sets(self, rules):
        """rules: [(class sequence, actions)] -> list of SubClassSet, indexed by first class."""
        sets = defaultdict(list)
        for seq, actions in rules:
            r = ot.SubClassRule(); r.GlyphCount = len(seq); r.Class = list(seq[1:])
            r.SubstLookupRecord = [self.record(*a) for a in actions]; r.SubstCount = len(actions)
            sets[seq[0]].append(r)
        out = []
        for c in range(max(sets) + 1):
            if c not in sets: out.append(None); continue
            cs = ot.SubClassSet(); cs.SubClassRule = sets[c]; cs.SubClassRuleCount = len(sets[c]); out.append(cs)
        return out

    def context2(self, first, classdef, sets):
        st = ot.ContextSubst(); st.Format = 2
        st.Coverage, st.ClassDef, st.SubClassSet = self.cov(first), classdef, sets
        st.SubClassSetCount = len(sets)
        return st

    def note_letters(self):
        return [self.cmap[c] for c in range(0x20, 0x7F)] + self.quotes

    def finish(self):
        font = self.font
        font.setGlyphOrder(self.base_order + self.new)
        glyf, hmtx = font["glyf"], font["hmtx"]
        hvar = font["HVAR"].table
        varmap = hvar.AdvWidthMap.mapping if hvar.AdvWidthMap else None
        if varmap is None:
            hvar.AdvWidthMap = ot.VarIdxMap(); varmap = hvar.AdvWidthMap.mapping = {
                g: i for i, g in enumerate(self.base_order)}
        fixed = 0xFFFFFFFF
        for name in self.new:
            glyf.glyphs[name] = Glyph(); hmtx[name] = (0, 0); varmap[name] = fixed
        for base, alt in self.ink_of.items():
            glyf.glyphs[alt] = self.composite([(base, 0, 0, 1)]) if glyf[base].numberOfContours else Glyph()
            hmtx[alt] = hmtx[base]; varmap[alt] = varmap[base]
        self.draw_notes(); self.draw_underlines()
        glyf.glyphOrder = font.getGlyphOrder()
        layers = {alt: [(base, 0)] for base, alt in self.ink_of.items() if glyf[base].numberOfContours}
        layers |= self.note_layers
        font["COLR"] = buildCOLR(layers, version=0, glyphMap=font.getReverseGlyphMap())
        font["CPAL"] = buildCPAL([[tuple(v / 255 for v in c) + (1,) for c in p] for p in (self.LIGHT, self.DARK)],
            paletteTypes=[ColorPaletteType.USABLE_WITH_LIGHT_BACKGROUND, ColorPaletteType.USABLE_WITH_DARK_BACKGROUND])
        self.classes(); self.kerning(); self.install(); self.rename()

    def composite(self, parts):
        g = Glyph(); g.numberOfContours = -1; g.components = []
        for i, (name, x, y, scale) in enumerate(parts):
            c = GlyphComponent(); c.glyphName, c.x, c.y = name, round(x), round(y)
            c.flags = 0x4 | (0x200 if len(parts) == 1 and scale == 1 else 0)
            if scale != 1: c.transform = [[scale, 0], [0, scale]]
            g.components.append(c)
        return g

    def draw_notes(self):
        """One zero-width composite per term, sitting above the first words of its phrase."""
        font, glyf = self.font, self.font["glyf"]
        self.note_layers = {}
        for name, text in self.notes.items():
            chars = [self.cmap[ord(c)] for c in text]
            def offsets(w):
                x, out = 0, []
                for g in chars: out.append(x); x += self.adv[w][g][0] * self.NOTE_SCALE + 4
                return [round(v) for v in out]
            base = offsets(400)
            draw = [(g, x) for g, x in zip(chars, base) if g != self.cmap[0x20]]
            keep = [i for i, g in enumerate(chars) if g != self.cmap[0x20]]
            glyf.glyphs[name] = self.composite([(g, x, self.NOTE_RISE, self.NOTE_SCALE) for g, x in draw])
            variations = []
            for axes, w in self.MASTERS:
                at = offsets(w)
                deltas = [(at[i] - base[i], 0) for i in keep] + [(0, 0)] * 4
                variations.append(TupleVariation(axes, deltas))
            font["gvar"].variations[name] = variations
            self.note_layers[name] = [(name + ".ink", 0)]
        # COLR layers must not be the colour glyph itself, so each note gets an ink twin.
        extra = []
        for name in self.notes:
            twin = name + ".ink"; extra.append(twin)
            glyf.glyphs[twin] = glyf.glyphs[name]; glyf.glyphs[twin].recalcBounds(glyf); font["hmtx"][twin] = font["hmtx"][name] = (0, glyf.glyphs[twin].xMin)
            font["HVAR"].table.AdvWidthMap.mapping[twin] = 0xFFFFFFFF
            font["gvar"].variations[twin] = font["gvar"].variations.pop(name)
            glyf.glyphs[name] = self.composite([(twin, 0, 0, 1)])
        self.new += extra; font.setGlyphOrder(self.base_order + self.new)

    def draw_underlines(self):
        from fontTools.pens.ttGlyphPen import TTGlyphPen
        glyf = self.font["glyf"]; extra = []
        at = list(self.adv)
        for w, name in self.ul.items():
            width = dict(zip(at, w)); pen = TTGlyphPen(None); left = -width[400] - 6
            pen.moveTo((left, -196)); pen.lineTo((left, -150)); pen.lineTo((0, -150)); pen.lineTo((0, -196)); pen.closePath()
            ink = name + ".ink"; extra.append(ink)
            glyf.glyphs[ink] = pen.glyph(); self.font["hmtx"][ink] = (0, left)
            self.font["HVAR"].table.AdvWidthMap.mapping[ink] = 0xFFFFFFFF
            grow = lambda m: (width[400] - width[m], 0)
            self.font["gvar"].variations[ink] = [TupleVariation(axes, [grow(m), grow(m), (0, 0), (0, 0)] + [(0, 0)] * 4)
                                                 for axes, m in self.MASTERS]
            glyf.glyphs[name] = self.composite([(ink, 0, 0, 1)]); self.note_layers[name] = [(ink, 0)]
        self.new += extra; self.font.setGlyphOrder(self.base_order + self.new)

    def classes(self):
        gdef = self.font["GDEF"].table
        defs = gdef.GlyphClassDef.classDefs
        stops = set(self.stops())
        for g in self.base_order:
            if g in stops: defs.pop(g, None)
            else: defs.setdefault(g, 1)
        for g in self.new: defs[g] = 1
        for g in self.marks: defs[g] = 3
        order = self.font.getReverseGlyphMap()
        sets = ot.MarkGlyphSetsDef(); sets.MarkSetTableFormat = 1
        sets.Coverage = [coverage(s, order) for s in self.filter_sets]; sets.MarkSetCount = len(sets.Coverage)
        gdef.MarkGlyphSetsDef = sets
        gdef.Version = max(gdef.Version, 0x00010002)

    def kerning(self):
        """Coloured letters kern exactly like the letters they copy."""
        order = self.font.getReverseGlyphMap(); ink = self.ink_of
        for lookup in self.font["GPOS"].table.LookupList.Lookup:
            if lookup.LookupType != 2: continue
            for sub in lookup.SubTable:
                cov = sub.Coverage.glyphs
                extra = [g for g in cov if g in ink]
                if sub.Format == 2:
                    for cd in (sub.ClassDef1.classDefs, sub.ClassDef2.classDefs):
                        cd.update({alt: cd[g] for g, alt in ink.items() if g in cd})
                    cov.extend(ink[g] for g in extra); cov.sort(key=order.__getitem__)
                else:
                    import copy
                    for pairs in sub.PairSet:
                        more = []
                        for p in pairs.PairValueRecord:
                            if p.SecondGlyph in ink:
                                q = copy.copy(p); q.SecondGlyph = ink[p.SecondGlyph]; more.append(q)
                        pairs.PairValueRecord = sorted(pairs.PairValueRecord + more, key=lambda p: order[p.SecondGlyph])
                        pairs.PairValueCount = len(pairs.PairValueRecord)
                    table = dict(zip(cov, sub.PairSet)) | {ink[g]: sub.PairSet[cov.index(g)] for g in extra}
                    cov[:] = sorted(table, key=order.__getitem__)
                    sub.PairSet = [table[g] for g in cov]; sub.PairSetCount = len(cov)

    def install(self):
        """Our lookups go first, so Geist's own ligatures and stylistic sets still apply after."""
        gsub = self.font["GSUB"].table
        shift = len(self.lookups)
        def bump(table):
            if isinstance(table, ot.SubstLookupRecord): table.LookupListIndex += shift
            for entry in table.iterSubTables(): bump(entry.value)
        bump(gsub.LookupList)
        for rec in gsub.FeatureList.FeatureRecord:
            rec.Feature.LookupListIndex = [i + shift for i in rec.Feature.LookupListIndex]
        gsub.LookupList.Lookup[:0] = self.lookups; gsub.LookupList.LookupCount = len(gsub.LookupList.Lookup)
        names = {"ss12": "Plain ink", "ss13": "Margin notes", "ss14": "More suggestions", "ss15": "Fewer suggestions"}
        for tag, indices in sorted(self.features.items()):
            rec = ot.FeatureRecord(); rec.FeatureTag = tag; rec.Feature = ot.Feature()
            rec.Feature.FeatureParams = None
            if tag in names:
                params = ot.FeatureParamsStylisticSet(); params.Version = 0
                params.UINameID = self.font["name"].addMultilingualName({"en": names[tag]}, self.font, mac=False)
                rec.Feature.FeatureParams = params
            rec.Feature.LookupListIndex = indices; rec.Feature.LookupCount = len(indices)
            records = gsub.FeatureList.FeatureRecord
            at = next((i for i, f in enumerate(records) if f.FeatureTag > tag), len(records))
            records.insert(at, rec); gsub.FeatureList.FeatureCount = len(records)
            for script in gsub.ScriptList.ScriptRecord:
                for lang in [script.Script.DefaultLangSys] + [l.LangSys for l in script.Script.LangSysRecord]:
                    lang.FeatureIndex = sorted([at] + [i + (i >= at) for i in lang.FeatureIndex])
                    lang.FeatureCount = len(lang.FeatureIndex)
                    if at <= lang.ReqFeatureIndex < 0xFFFF: lang.ReqFeatureIndex += 1

    def save(self, path):
        """fontTools writes everything except GSUB, which has its own packer."""
        from fontTools.ttLib import newTable
        gsub = self.font["GSUB"]; raw = newTable("GSUB"); data = pack(self.font)
        raw.compile = lambda font: data
        self.font["GSUB"] = raw
        try: self.font.save(path)
        finally: self.font["GSUB"] = gsub

    def rename(self):
        name = self.font["name"]; family = self.family; ps = family.replace(" ", "")
        for rec in list(name.names):
            text = rec.toUnicode()
            if rec.nameID in (1, 3, 4, 6, 16, 18, 25): new = text.replace("Geist", ps if rec.nameID in (6, 25) else family)
            elif rec.nameID == 0: new = text + "; phrase tables (c) 2026 the " + family + " authors"
            elif rec.nameID == 7: name.removeNames(nameID=7); continue
            else: continue
            name.setName(new, rec.nameID, rec.platformID, rec.platEncID, rec.langID)
        self.font["post"].formatType = 3.0
