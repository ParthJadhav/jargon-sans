"""Read text through the compiled font with HarfBuzz and turn glyphs back into words."""
import uharfbuzz as hb
from fontTools.ttLib import TTFont


class Reader:
    def __init__(self, path, names):
        self.font = hb.Font(hb.Face(hb.Blob.from_file_path(str(path)))); self.names = names
        font = TTFont(path, lazy=True); letter = {}
        for u, g in font.getBestCmap().items(): letter.setdefault(names[font.getGlyphID(g)], chr(u))
        self.chars = {chr(u) for u in font.getBestCmap()} - {"\n"}
        self.char = [(letter[n], False) if n in letter else (letter[n[:-3]], True) if n.endswith(".hl") and n[:-3] in letter else ("", None) if n in ("x.run", "x.first") else (f"<{n}>", False) for n in names]

    def known(self, c): return c in self.chars

    def shape(self, text, **features):
        b = hb.Buffer(); b.add_str(text); b.guess_segment_properties(); hb.shape(self.font, b, {"liga": False, **features}); return b

    def read(self, text, mark="[]", **features):
        """The text as drawn, with the terms between the two marks."""
        out, on = [], False
        for g in self.shape(text, **features).glyph_infos:
            ch, term = self.char[g.codepoint] if g.codepoint < len(self.char) else (f"<{g.codepoint}>", False)
            if term is None: continue                       # a letter that was swept
            if term != on and mark: out.append(mark[0 if term else 1])
            on = term; out.append(ch)
        return "".join(out) + (mark[1:] if on else "")
