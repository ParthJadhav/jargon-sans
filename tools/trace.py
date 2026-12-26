"""Watch the helper glyphs change, lookup by lookup. usage: python -m tools.trace "sentence" """
import sys

import uharfbuzz as hb

from tests.run import NAMES, reader

R = reader(); b = hb.Buffer(); b.add_str(sys.argv[1]); b.guess_segment_properties(); last = [None]


def look(message):
    if message.startswith("end lookup"):
        row = " ".join(n for n in (NAMES[i.codepoint] for i in b.glyph_infos) if n[0] in "%@" or n[:2] in ("s.", "x."))
        if row != last[0]: print(message.split()[2], row); last[0] = row
    return True


b.set_message_func(look); hb.shape(R.font, b)
