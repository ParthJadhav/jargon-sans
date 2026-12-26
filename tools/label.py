"""Ask a local model what messages describe: it chooses from a short list for every message. Runs in .gen/venv (vLLM).

usage: label.py MODEL IN OUT    IN: one json per line, {"text": ..., "list": [terms that might fit]}; OUT: the same with "says": [[words, term, sure?]]
"""
import json, os, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.lexicon import load

ASK = """People ask an AI to build things for them. When they do not know the proper name of something, they describe it in everyday words. Find those descriptions.

Rules:
- A description counts if an expert would say "you mean ..." and the request still says the same with the name in place of those words.
- Ordinary wishes do not count: changing a colour, a size, a number, a text, a sound or an amount; adding a plain field, page, link or button; sorting a list; translating or deleting something; undoing the last change; fixing a plain bug.
- Where the request already uses the name or a common word for it, nothing has to be replaced, so that does not count either.
- Different parts of the request can have different names. If two names fit the same words, choose the one that fits best.
- A name only fits if its whole meaning fits. If something is described but no name on the list fits, leave it out.

Names that might fit:
{list}

The request:
"{text}"

For each description, write one line in this form:
exact words copied from the request => name
Copy all the words that describe it, from the request and not from the list above. Put a question mark after the name if you are not certain. If there is no description, write only: none"""


def answer(text, reply, names):
    out = []
    for line in reply.splitlines():
        words, arrow, name = line.partition("=>")
        if not arrow: continue
        sure = "?" not in name; name = name.strip().strip('?."* ').lower(); words = words.strip().strip("-* ").strip('"')
        if name not in names: continue
        at = text.lower().find(words.lower())
        if at >= 0 and words: out.append([text[at:at + len(words)], names[name], sure])
    return out


def main():
    model, source, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); terms = {t.name: t for t in load()}; rnd = random.Random(0)
    names = {n.lower(): n for n in terms} | {t.plural.lower(): t.name for t in terms.values()}
    rows = [json.loads(l) for l in source.read_text().splitlines()]; done = sum(1 for _ in out.open()) if out.exists() else 0; rows = rows[done:]
    from vllm import LLM, SamplingParams
    llm = LLM(model, max_model_len=2048, gpu_memory_utilization=float(os.environ.get("MEM", .92)), max_num_seqs=96, max_num_batched_tokens=4096, enable_prefix_caching=True, kv_cache_memory_bytes=int(float(os.environ.get("KV", 4.5)) * 2**30), limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    t0 = time.time(); found = 0
    with out.open("a") as f:
        for a in range(0, len(rows), 2000):
            part = rows[a:a + 2000]; asks = []
            for r in part: c = [x for x in r["list"] if x in terms]; rnd.shuffle(c); asks.append([{"role": "user", "content": ASK.format(text=r["text"], list="\n".join(f"- {n}: {terms[n].meaning}" for n in c))}])
            res = llm.chat(asks, SamplingParams(temperature=0, max_tokens=200), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            for r, x in zip(part, res): r["says"] = answer(r["text"], x.outputs[0].text, names); r["raw"] = x.outputs[0].text; found += len(r["says"]); f.write(json.dumps(r) + "\n")
            f.flush(); print(f"{time.time() - t0:.0f}s {a + len(part)}/{len(rows)} labelled, {found} descriptions", flush=True)


if __name__ == "__main__": main()
