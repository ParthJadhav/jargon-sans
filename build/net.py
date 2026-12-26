"""The network in whole numbers, exactly as the font computes it.

finder   Memories: h = round(keep[word] * h + add[word]), from -STEP to STEP. Half of them hold what
         came before a word, the other half the word itself and what follows. Every memory (what
         it says depends on the kind of the word) and every nearby word adds a whole number to three counters per word (start, go on, action);
         a counter above zero means yes. Every sentence is read on its own.
namer    Terms are sorted into topics, topics into areas. A running score per area over the words of a
         description, from 0 to TOP, opens the areas that beat `wide_bar`. Then the topics in those are
         scored, and the terms of the topics that beat `bar`. All of them start higher where the finder
         was more sure. The term with the highest score wins, if it beats `need`.
"""
import numpy as np

KEEPS = (0., .5, .8, 1.)
STEP = 7                         # a memory holds -7..7
UNIT = 8                         # a counter moves in eighths
SPAN = 63                        # and stays within -64..63
SENSITIVITY = {"ss14": -5, "ss15": 5}  # more suggestions, or higher confidence only
TOP = 63                         # the highest score of a term
FAINT = 8                        # a sentence without any description gets another look: there a start may be this far below zero
WINDOW = (-2, -1, 0, 1, 2)
BEFOREHAND, AFTERWARDS = 20, 14   # words around a description that help to name it
SURE = (-FAINT, 0, 4, 9, 16, 28) # steps of the start counter: how sure is the finder?
TAIL = 8                         # signs and spaces that may follow a description before the next word
KINDS = ("a", "the", "plural", "bare", "do", "have", "use", "ongoing")       # "a toast", "the toast", "toasts", "toast", "add a toast", "(should) have a toast", "(let people) use a toast"
STOP, END = 2, 3                 # tokens of vocab.py
clip = lambda x, lo, hi: max(lo, min(hi, x))


def reach(ids, spans):
    """Which words are read to name each description: some that follow, up to the next stop, and some before it.
    No word is read twice. spans: [(first, last)], ids: the tokens. -> [(first, last)]"""
    out, free = [], 0
    for k, (a, b) in enumerate(spans):
        end = b; wall = spans[k + 1][0] if k + 1 < len(spans) else len(ids)
        while end + 1 < wall and end < b + AFTERWARDS and ids[end + 1] not in (STOP, END): end += 1
        start = a
        while start > free and start > a - BEFOREHAND and ids[start - 1] != END: start -= 1
        out.append((start, end)); free = end + 1
    return out


def step(keep, add, h):
    return int(clip(np.rint(KEEPS[keep] * h + add), -STEP, STEP))


class Net:
    def __init__(self, finder, namer=None, vocab=None):
        self.f, self.n = finder, namer; self.loose = {STOP} | {vocab.index[w] for w in LOOSE if vocab and w in vocab.index}

    def save(self, path, names):
        """Everything as small whole numbers. names: the terms, in the order of the lexicon the network learned."""
        own, area = np.zeros(len(names), int), np.zeros(len(self.n["topics"]), int)
        for c, members in enumerate(self.n["topics"]): own[members] = c
        for c, members in enumerate(self.n["areas"]): area[members] = c
        small = lambda x: np.asarray(x).astype(np.int8)
        np.savez_compressed(path, names=np.array(names), own=own.astype(np.uint8), area=area.astype(np.uint8), need=self.n["need"], bar=self.n["bar"], wide_bar=self.n["wide_bar"], window=small(self.f["window"]),
                            **{"f_" + k: small(v) for k, v in self.f.items() if k != "window"}, **{"n_" + k: small(self.n[k]) for k in ("weight", "bias", "sure", "gate", "gate_bias", "gate_sure", "wide", "wide_bias", "wide_sure")})

    @classmethod
    def load(cls, path, names, vocab):
        z = np.load(path); assert list(z["names"]) == list(names), "the lexicon has changed since the network was trained"
        f = {k[2:]: z[k].astype(int) for k in z.files if k[:2] == "f_"} | {"window": z["window"].astype(int).tolist()}
        n = {k[2:]: z[k].astype(int) for k in z.files if k[:2] == "n_"} | {k: int(z[k]) for k in ("need", "bar", "wide_bar")}
        n["topics"], n["areas"] = ([np.flatnonzero(z[k] == c).tolist() for c in range(int(z[k].max()) + 1)] for k in ("own", "area"))
        return cls(f, n, vocab)

    def counters(self, ids):
        """Three counters per word, in the font's order of adding."""
        f, n = self.f, len(ids); z = np.tile(np.asarray(f["bias"]), (n, 1)).astype(int)
        def add(i, d): z[i] = np.clip(z[i] + d, -SPAN - 1, SPAN)
        k = f["fore_add"].shape[1]
        for m in range(k):
            h = 0
            for i, w in enumerate(ids): add(i, f["mix"][m, f["kind"][w], h + STEP]); h = step(f["fore_keep"][w, m], f["fore_add"][w, m], h)
        for m in range(f["back_add"].shape[1]):
            h = 0
            for i in reversed(range(n)): h = step(f["back_keep"][ids[i], m], f["back_add"][ids[i], m], h); add(i, f["mix"][k + m, f["kind"][ids[i]], h + STEP])
        for j, o in enumerate(f["window"]):
            for i in range(n):
                if 0 <= i + o < n and END not in ids[min(i, i + o):max(i, i + o)]: add(i, f["near"][j, ids[i + o]])
        return z

    def habits(self, texts):
        """For every backward memory its levels, the most frequent first. Shapers try them in this order."""
        f = self.f; seen = np.zeros((f["back_add"].shape[1], 2 * STEP + 1), int)
        for ids in texts:
            for m in range(len(seen)):
                h = 0
                for w in reversed(ids): seen[m, h + STEP] += 1; h = step(f["back_keep"][w, m], f["back_add"][w, m], h)
        f["often"] = np.argsort(-seen, axis=1, kind="stable")

    def spans(self, ids):
        """[(first, last, is it an action?, how sure: 0 to 5)]. While a description goes on, no other one starts. One word is no description."""
        z = self.counters(ids); out, a = [], 0
        def run(a, b, low):
            got, on = [], False
            for i in range(a, b):
                if on and z[i, 1] > 0: got[-1][1] = i
                elif z[i, 0] > low: got.append([i, i, bool(z[i, 2] > 0), sum(bool(z[i, 0] > s) for s in SURE) - 1]); on = True
                else: on = False
            return [s for s in got if s[0] < s[1]]
        for b in [i for i, w in enumerate(ids) if w == END] + [len(ids)]: out += run(a, b, 0) or run(a, b, -FAINT); a = b + 1
        for s in out:
            for _ in range(3): s[1] -= s[1] > s[0] and ids[s[1]] in self.loose
        return [tuple(s) for s in out if s[0] < s[1]]

    def name(self, ids, sure):
        """(term, score) for a description and the words around it, or (None, need)."""
        n = self.n; best, term = int(n["need"]), None
        def run(weight, bias, more):
            s = np.clip(bias.astype(int) + int(more[sure]), 0, TOP)
            for w in ids: s = np.clip(s + weight[w], 0, TOP)
            return s
        areas, topics, scores = run(n["wide"], n["wide_bias"], n["wide_sure"]), run(n["gate"], n["gate_bias"], n["gate_sure"]), run(n["weight"], n["bias"], n["sure"])
        for area, inside in enumerate(n["areas"]):
            for c in inside if areas[area] > n["wide_bar"] else ():
                for t in n["topics"][c] if topics[c] > n["bar"] else ():
                    if scores[t] > best: best, term = int(scores[t]), int(t)
        return term, best

    def read(self, ids):
        """[(first, last, is it an action?, term or None, score)]"""
        spans, out, last, came = self.spans(ids), [], None, 0
        for (a, b, do, sure), (x, y) in zip(spans, reach(ids, [s[:2] for s in spans])):
            t, score = self.name(ids[x:y + 1], sure)
            if END in ids[came:a]: last = None
            came = b
            if t is not None and t == last: t = None                # said twice in a sentence, named once
            last = last if t is None else t; out.append((a, b, do, t, score))
        return out


# The model can use a whole description as evidence while replacing only
# its main instruction. Keep a problem statement and a trailing trigger.
IMPERATIVES = ("make", "add", "show", "let", "use", "give", "build", "fix", "create", "put", "turn", "set")
PREFIX_LIMIT = 12
THE = ("the", "that", "this", "your", "our", "its", "their", "his", "her")
MANY = ("those", "these", "some", "few", "many", "several", "multiple", "all", "two", "three")
BEFORE = ("a", "an", "the", "my", "your", "our", "this", "that", "some", "any", "no", "its", "their", "his", "her")
LOOSE = ("and", "then", "also", "but", "plus", "so", "or", "because", "the", "a", "an", "my", "your", "their", "our", "when", "if", "while", "that", "which",
         "to", "of", "after", "before", "until", "from", "as", "is", "are")                    # a description does not end in these
SHOULD = ("should", "must", "could", "might", "will", "would")
WANT = ("want", "wants", "wanted", "need", "needs", "needed", "with", "without", "of", "for", "get", "gets", "has", "having", "like", "be",
        "is", "are", "it's", "add", "see", "show", "include", "including", "using", "into")
WHO = ("people", "users", "user", "players", "player", "customers", "customer", "visitors", "them", "everyone", "someone", "anyone", "guests", "members", "clients", "students", "kids", "admins", "staff",
       "viewers", "readers", "friends", "me", "us", "him", "her", "it")
LET = ("let", "lets", "letting", "have")
ALLOW = ("allow", "allows", "want", "wants", "ask", "need", "enable", "force", "for")
CAN = ("can",)
HAVE = ("add", "use", "build", "design", "show", "write", "give it", "set up", "create")
# What a description that sounds like an action becomes behind certain words, the nearest first: "the [[toast]]", "i need [[a toast]]", "it should [[have a toast]]", "let people [[use a toast]]"
AFTER = (((("keep", "keeps", "kept"),), "ongoing"), ((BEFORE,), "bare"), ((WANT,), "a"), ((SHOULD,), "have"), ((CAN,), "use"), ((WHO, LET), "use"), ((("to",), WHO, ALLOW), "use"))


def form(term, kind):
    """How a term is written in place of a description."""
    from .face import starts_with_vowel
    name = term.plural if kind == "plural" else term.name
    a = "" if term.kind == "m" else "an " if starts_with_vowel(name) else "a "; act = term.action or f"{term.verb} {a}{name}"; usual = term.verb in HAVE and not term.action
    if kind == "ongoing":
        # "keeps making things up" describes a problem, not a request to fix it.
        if name == "hallucination": return "hallucinating"
        if name == "overfitting": return name
        verb, space, rest = act.partition(" ")
        if verb in ("fix", "avoid", "prevent"): return "experiencing " + a + name
        if verb in ("run", "set", "split", "snap", "wrap", "trim", "cut", "ship", "pin", "commit", "plan", "fit", "one-shot", "let"):
            verb += verb[-1]
        elif not verb.endswith("ee"): verb = verb.removesuffix("e")
        return verb + "ing" + space + rest
    return {"a": a + name, "the": "the " + name, "do": act,
            "have": f"have {a}{name}" if usual else act, "use": f"use {a}{name}" if usual else act}.get(kind, name)


def draw(net, vocab, terms, text, mark="[]"):
    """The text as the font shows it."""
    toks = vocab.read(text); ids = [t[0] for t in toks]; out, at = "", 0
    group = lambda ws: {vocab.index[w] for w in ws if w in vocab.index}
    the, many, before, after = group(THE), group(MANY), group(BEFORE), [([group(ws) for ws in back], new) for back, new in AFTER]
    for a, b, do, t, _ in net.read(ids):
        if t is None: continue
        moved = False
        for i in range(a + 2, min(b, a + PREFIX_LIMIT + 1)):
            if ids[i - 1] == STOP and ids[i] in group(IMPERATIVES):
                a, do, moved = i, True, True
                break
        for i in range(a + 3, b):
            if ids[i] == vocab.index.get("when") and ids[i - 1] not in net.loose | group(("even", "only")):
                b = i - 1
                break
        behind = toks[b + 1][1] if b + 1 < len(toks) else len(text)
        while b > a and ids[b] == STOP: b -= 1                # a comma at the end stays
        i, j = toks[a][1], toks[b][2]
        while j < len(text) and text[j].isalnum(): j += 1           # the rest of a word with letters the font has no words for
        if behind - j > TAIL: continue
        kind = "do" if do else "plural" if ids[a] in many else "the" if ids[a] in the else "a"
        if kind == "a" and a and ids[a - 1] in before: kind = "bare"
        if kind == "do": kind = next((new for back, new in after if len(back) <= a and all(ids[a - 1 - i] in ws for i, ws in enumerate(back))), kind)
        said = form(terms[t], kind)
        if not moved and text[i].isupper(): said = said[0].upper() + said[1:]
        out += text[at:i] + mark[:1] + said + mark[1:]; at = j
    return out + text[at:]
