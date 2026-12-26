"""Ask a local model for the messages people type when they lack the word. Runs in .gen/venv (vLLM).

usage: write.py MODEL OUT KIND ROUNDS SEED [FILE]    KIND: said | like | ways | plain | named | combo | open; FILE: only these terms, one per line
said:  one line per message, term<TAB>message, the describing words in [[a thing]] or {{an action}}
like:  the same in the many shapes real wishes have, with examples
ways:  many descriptions of one term in a row, each in other words, in the sentence the term usually sits in
plain: ordinary messages that describe nothing
named: messages by people who know the word, so there is nothing to replace
combo: messages that describe one to three things at once, <term>...</term> around the words for each
open:  whatever people ask for in a project, unmarked; tools/label.py says what they describe
"""
import json, os, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.lexicon import load

WHO = """a streamer who has never coded | a teenager making their first game | a startup founder in a hurry | a graphic designer | a photographer building a portfolio
a student doing a class project | a small shop owner | a junior developer in their first job | a teacher making a classroom tool | a data analyst who mostly uses spreadsheets
a hobby game maker | a marketing person | a retired engineer | a musician | a nurse with an app idea | a recruiter automating their work | a dungeon master | a restaurant owner
a backend developer who hates css | a frontend developer who avoids databases | a youtuber | a product manager | a non-native english speaker with simple words | a sysadmin
a person typing on their phone while walking | an indie hacker | a fitness coach | a grandparent | a university researcher | a freelancer with a picky client
a truck driver | a wedding planner | a librarian | a farmer | a lawyer with no time | a kid of eleven | a carpenter | a radio host | a physics student | a nanny | a tattoo artist | an accountant | a football coach | a florist | a mechanic
an estate agent | a priest | a chef | a vet | a hairdresser | a biologist | a volunteer at a food bank | a speedrunner | an animator | a tester who finds everything""".replace("\n", " | ").split(" | ")
WHAT = """a recipe site | a to-do app | a shooter game | an online shop | a booking system for a salon | a discord bot | a platformer game | a chat app | a company dashboard | a blog
a fitness tracker | a budgeting app | a school website | a racing game | an ai chatbot for customer support | a photo gallery | a job board | a survival game | a music player
a calendar app | a wedding website | a ticket shop | a forum | a tower defense game | a dating app | an internal admin tool | a python script | a browser extension | a news site
a map of hiking trails | a quiz app | a landing page for a startup | an rpg | an inventory tracker | a podcast site | an ai writing assistant | a payment page | a stock tracker
a social network for pet owners | a horror game | a real estate site | a notes app | an api for partners | a mobile game | a kanban tool | a language learning app
a dentist's website | a family budget sheet | a scheduling tool for nurses | a farm shop | a club membership page | a parking app | a print shop | a museum audio guide | a delivery tracker | a warehouse scanner
a church newsletter | a comic reader | a tutoring platform | a car rental site | a bakery order form | a community garden map | a bike repair log | a voting page for a school | a charity donation page | a pet sitting app
a fishing game | a card battler | a city builder | a cooking game | a stealth game | a rhythm game | a roguelike rpg | a zombie game | a golf game | a farming game | a puzzle game with physics | a co-op space game
a telegram bot | a cli tool | a plugin for an editor | a scraper for house prices | an ai that sorts emails | a coding agent working in their repo | a voice assistant for a shop | a newsletter tool | a wiki for the office""".replace("\n", " | ").split(" | ")
ELSE = {"media": """a youtube video about cooking | a podcast with two guests | a wedding film | photos for an online shop | a poster for a band | a short horror film | a twitch stream | a travel vlog | an interview | a music video | family photos
a logo for a cafe | a trailer for their game | a lecture recording | an instagram reel | an audiobook | a documentary about bees | a flyer for a school party""", "data": """a sales spreadsheet | a survey with 800 answers | sensor readings from a greenhouse | exam results | hospital waiting times
football statistics | a year of bank statements | a website's visitor numbers | a thesis in biology | a customer list with mistakes in it | weather data | an experiment with two groups | delivery times of a courier"""}
ELSE = {k: v.replace("\n", " | ").split(" | ") for k, v in ELSE.items()}
ANGLE = """what it looks like | what it does, step by step | the exact moment it should happen | what goes wrong without it, as a complaint | what somebody would be able to do then | what it is like in daily life, away from computers | how a child would say it
the way someone in a hurry says it, half a sentence | what the user sees and feels | what they saw in another app, site, game or film | before and after: now it does this, it should do that | what must never happen again | an example with real names and numbers
the smallest detail of it that gives it away | what it is for, not how it works | what they tried themselves and why that was bad | a question: can it ..., is there a way to ... | what other people keep asking them for""".replace("\n", " | ").split(" | ")
HOW = """all lowercase, no punctuation, sloppy | short and blunt, under 10 words | two sentences: first the problem, then what they want | polite, full sentences | rambling, 25 to 40 words, with the point in the middle
complaining that something is annoying, without saying please | a question that starts with can you or is there a way | describing what they saw in another app and want too | slang and abbreviations like u, pls, rn, tbh
starts with a detail about their project, then the wish | an order starting with a verb | explains why they need it at the end | says what happens now, then what should happen | very simple words only | a few small typos
one long sentence with commas | mentions a specific button, page or character by name""".replace("\n", " | ").split(" | ")
TOPIC = """changing colors, sizes, spacing or fonts | fixing a plain bug or a crash | renaming or moving files | writing or fixing some text on a page | explaining what some code or a file does | adding a simple field, page or button
changing a number, limit or price | swapping a picture or a logo | asking a question about their project | installing or updating something | running the tests, the build or the app | deleting something they no longer want
translating or shortening a text | a general question that has nothing to do with software | everyday chat with an assistant about food, travel, school or work | telling the ai it did something wrong and what it should have been | adding data or items to a list
changing how fast, strong, big or many something in their game is | connecting two things they already have | asking for ideas or opinions | a whole small website or app in two or three sentences: what it is for, which pages, what they should say
undoing or going back to how it was | putting something somewhere else on the page | a wrong total, date, name or picture | what a screen should list, in which order and with which columns | who the page is for and how it should sound
saving, committing, pushing or sending something | giving a character, a room or a card a different look or name | an email, a post or a letter they need | a sum, a formula or a report over their own data | what should happen after a click, in plain words: go to that page, send that mail, show that text
how to do something on their computer | adding one more of what is already there | removing a word, a line, a column or a section | what is broken, since when, and what they already tried""".replace("\n", " | ").split(" | ")
PLAINLY = """very short, 3 to 7 words | one long sentence with two or three details | two sentences: what is wrong, what they want | three or four sentences | all lowercase, no punctuation | casual, with slang and small typos | polite, with please and thanks | blunt orders
names the page, file or thing first | says why in half the sentence | asks a question | two or three small wishes in one message | starts with can you | starts with i | mentions what the ai did before | exact words in quotes inside the message | full of numbers""".replace("\n", " | ").split(" | ")

SAID = """People ask an AI to build things for them. Often they do not know the proper name of what they want, so they describe it.

The concept: {name}. It means: {meaning}.
{near}
Write 10 messages from {who}. The project is {what}. Style: {how}.
Every message must make an expert think "you mean {article}{name}". Never use the words "{name}" or a close variant. Say what it does, looks like or feels like in this project, a different way each time. Do not copy the definition.

Mark the words that describe the concept. An expert who sees only the marked words must be able to name it, so never mark something vague like "it works better".
- [[...]] when they are a thing, with its article. The message must still read well with "{thing}" in their place: add [[that little thing]] to my page
- {{{{...}}}} when they are a whole action, wish or complaint. The message must still read well with "{action}" in their place: on the checkout page {{{{make it do this and that}}}}, thanks
Use {mix}. Exactly one marked part per message. Leave words about where, when or for whom outside the marks if they are not part of the concept.

One message per line, no numbers, no quotes, nothing else."""
SHAPE = """says how a named part of the project should behave: the ___ should ... | when this happens, that should happen | the problem first, then the wish, in two short sentences | only the problem or complaint; what they want is clear from it
i want / i need people to be able to ... | dont do this, do that instead | tells the ai what to do, step by step | names what they already have, then what is missing | a wish in the middle of a longer story about their users or players
starts with let me / let people / let players | how do i ... | can it ... instead of ... | compares with a well-known app, site or game | very short, 5 to 9 words, no introduction | two sentences where the second one explains the first
says what must never happen | says what the user sees, hears or feels, not what it is | two wishes in one message, the second one about something ordinary like a color, a text or a price (only the first is marked)
an example with real names or numbers from the project | half a sentence, like a note to self | annoyed, something keeps going wrong | explains to the ai like to a new colleague | names the button, page, enemy or file it is about, then what it should do""".replace("\n", " | ").split(" | ")
SHOWN = """tooltip: nobody gets what the little icons do. {{when the mouse sits on one a few words about it should pop up}}
rate limiting: some guy hit our signup 4000 times last night, {{only let each person call it so many times a minute}}
coyote time: falling off ledges feels unfair, {{still let me jump when im a tiny bit late}}
pagination: orders page loads all 9000 rows. {{give me 50 and a way to click to the next ones}}
dark mode: my eyes hurt at night, the site should {{have a black background with light letters}} after 8pm
soft delete: {{when somebody removes a post dont really wipe it, hide it so we can bring it back}}
few-shot examples: it keeps formatting the answers wrong, {{show it two or three good ones first}} and then ask
accordion: faq is a wall of text. every question {{should fold open when you tap it and close the others}}
webhook: i want the shop to {{ping our server by itself the moment an order comes in}}
loot table: how do i {{decide what each monster can drop and how likely every item is}}
two-factor authentication: after the password they {{should also have to type a code from their phone}}
memory leak: {{the longer the app is open the more memory it eats}} until my laptop dies
breadcrumbs: visitors get lost in the categories, put [[a little trail at the top that shows where they are]]
dry run: before it touches the real files i want it to {{only tell me what it would change}}
knockback: enemies {{should fly back a bit when i hit them}}
CSV export: accounting wants {{to get the whole table out so they can open it in excel}}
optimistic update: like button feels slow, {{count it right away and fix it later if the server says no}}
health check: is there [[some address our monitor can call to see if the server is still alive]]
system prompt: the bot needs [[a fixed set of rules it reads before every chat]]
hotfix: the live site is broken, {{get this one small repair out now without the rest}}""".splitlines()
LIKE = """People ask an AI to build things for them. Often they do not know the proper name of what they want, so they say what it should do.

The concept: {name}. It means: {meaning}.
{near}
Write 10 messages the way real people type them. Each from somebody else (say {who} or {who2}) and about another project (say {what} or {what2}).
Shape of most of them: {how}. The others: {how2}.
Every message must make an expert think "you mean {article}{name}". Never use the words "{name}" or a close variant. Use everyday words and concrete details of the project, no definitions, no marketing tone.
{used}
Mark all the words that say what {name} is or does, the ones that would go if the person had known the name: {{{{...}}}} around a wish, a behaviour or a complaint, [[...]] around a thing with its article. Exactly one marked part per message, and an expert must be able to name the concept from it. Leave the rest of the story outside.

For other concepts it looks like this:
{shown}

One message per line, only the message, no numbers, no quotes, no concept name, nothing else."""
WAYS = """The concept: {name}. It means: {meaning}.
{near}
{who} is working on {what} and needs {article}{name}, but has no idea what it is called. Write 16 things this person could say to get it, {form}.
Take these sides of it in turn: {angle}.
Real people talk like this: simple spoken words and concrete things from their project (its pages, people, items, numbers). No fancy synonyms, no technical words, no definitions.
{used}Every line uses other words than the lines before it. An expert who reads only that line must think of {article}{name} and of nothing else. Never use the words "{name}" or a close variant. From 3 to 16 words each.
One per line, no numbers, no quotes, nothing else."""
AS_THING = 'as a thing, starting with a word like "a", "that", "some" or "those"'
AS_WISH = 'as an order, a wish or a complaint to whoever builds it: make, let, keep, stop, show, when ..., it should ..., why does ...'
USED = "Too many people have used these words for it already, so do without them: {}.\n"
PLAIN = """Write 16 messages that people type to an AI assistant that builds things for them. Half are from {who}, working on {what}; half are from other people with projects of their own, each a different one.
All of them ask for something ordinary: {topic}; {topic2}; {topic3}.
Shapes: {how}; {how2}; {how3}.
They are full of real details: names, numbers, prices, colours, dates, file names, the exact words a page should say. They use only words everybody knows, like page, button, menu, list, table, picture, form, link, level, enemy, score.
None of them describes a feature, an effect or a technique that experts have a special name for. If a developer, designer or game maker would say "ah, you want a ...", leave it out.
One message per line, no numbers in front, no quotes around them, nothing else."""


NAMED = """Write 8 messages that people who know their field type to an AI assistant while building {what}, {what2} and other things.
Every message uses the term "{name}" itself, the way a developer, designer or game maker casually would: adding one, changing one, fixing one, saying where it goes, when it shows or what it should contain. Several say in the same message what it should do or look like.
Shapes: {how}; {how2}. Some all lowercase, some very short, some two sentences.
One message per line, no numbers, no quotes, nothing else."""

COMBO = """People ask an AI to build things for them. Often they do not know the proper names of what they want, so they describe it in everyday words.

Concepts:
{list}

Write 10 messages the way real people type them, each from somebody else (say {who} or {who2}) and about another project (say {what} or {what2}).
- Six of them describe two of these concepts in the same message, the way someone asks for two things that go together or lists what is still missing. One describes three. Three describe one concept and also ask for something ordinary, like a colour, a text, a number or a plain button.
- Never use the names of the concepts or close variants. Say what should happen, what it looks like or what goes wrong, with concrete details of the project. No definitions, no marketing tone.
- Every description must be clear enough that an expert thinks "you mean ...". Use each concept about equally often.
Shape of most of them: {how}. The others: {how2}.

Put the number of the concept around all the words that describe it, the ones that would go if the person had known the name: <3>words</3>. Leave ordinary wishes and joining words like "and" outside.
For example, with 1 = toast and 2 = pagination: <1>show a little note in the corner for a second</1> after saving, and <2>split the orders up so i can click through 50 at a time</2>

One message per line, only the message, no numbers in front, no quotes, nothing else."""
AREA = {"ui": """how pages look: space, sizes, colours, letters | how things move and react when touched or clicked | long lists, tables and finding things in them | forms and typing things in | menus and getting around the site
messages, warnings and what shows while waiting | charts and numbers on a page | the site on a phone | people who cannot see or use a mouse well | pictures, videos and sound on a page | writing and editing text together | selling things in a shop""",
"backend": """speed, slow pages and servers | logging in, passwords and who may see what | saving and finding data | sending emails and messages | payments, prices and subscriptions | talking to other services | putting out new versions safely
things that break, crash or get lost at night | many people using it at the same time | getting found on google and links | files and uploads | keeping bad people and spam out | jobs that run by themselves""",
"craft": """cleaning up messy code | making sure nothing breaks | working with git and other people's changes | deciding what to build and in which order | finding the cause of a strange bug | explaining the project to new people | how the parts of a program fit together""",
"ai": """telling an AI coding agent how it should work: ask first, check its work, split up the job, remember things | making a chatbot answer better, from their own documents, in the right format | the ai making things up, forgetting things or costing too much
teaching a model with their own data | making or changing pictures, voices, music and videos with ai | several ai helpers working together""",
"game": """how jumping, moving and hitting feels | enemies and how they behave | levels, maps and the camera | items, money, points and getting stronger | playing with friends online | how the game looks and sounds | menus, saving and settings | fairness and difficulty | their live stream and chat""",
"data": """a spreadsheet with too many rows | finding out what the numbers really say | a report for the boss | cleaning up a messy export | guessing what will happen next month | a graph for a paper""",
"media": """editing a video for youtube | sound and voices in a recording | photos that did not come out right | graphics for a stream or a logo"""}
OPEN = """Write 14 messages that {who} types to an AI assistant while working on {what}. They are about: {area}.
This person knows what they want but not what it is called, so they say it in their own everyday words: what should happen, what looks or feels wrong, what they saw somewhere else. Mix them the way real chats are mixed: about half ask for something that behaves in a particular way, a few want two things at once, a few complain about a problem, and the rest are small ordinary requests like changing a text, a colour, a number or adding a simple field.
Never use technical or design terms. Concrete details, no two about the same thing. Style: {how}.
One message per line, no numbers, no quotes, nothing else."""


def near(terms, k=3):
    """The terms easiest to mix up with each one, so messages can steer clear of them."""
    f = ROOT / "data/near.json"
    return json.loads(f.read_text()) if f.exists() else {}


def worn(folder=ROOT / "data/written", k=30):
    """The words most messages about a term use: term -> the ones that set it apart, the most used first."""
    from collections import Counter, defaultdict
    from build import corpus
    here, all_ = defaultdict(Counter), Counter()
    for term, text, a, b, _ in corpus.read(sorted(folder.glob("gemma*.tsv")) + sorted(folder.glob("ways*.tsv"))): w = {x for x in re.findall(r"[a-z]{3,}", text[a:b].lower())}; here[term].update(w); all_.update(w)
    return {t: [w for w, _ in sorted(c.items(), key=lambda x: -x[1] ** 1.5 / (all_[x[0]] + 200))[:k]] for t, c in here.items()}


def main():
    model, out, kind, rounds, seed = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    rnd = random.Random(seed); terms = load(); by = {t.name: t for t in terms}; close = near(terms); asks = []; old = worn() if kind in ("ways", "like") else {}
    used = lambda t: USED.format(", ".join(rnd.sample(old[t.name], min(9, len(old[t.name]))))) if t.name in old and rnd.random() < .8 else ""
    if len(sys.argv) > 6: terms = [t for t in terms if t.name in set(Path(sys.argv[6]).read_text().splitlines())]
    for _ in range(rounds):
        for t in range(800) if kind in ("plain", "open") else terms:
            who, what, how = rnd.choice(WHO), rnd.choice(WHAT), rnd.choice(HOW)
            if kind == "plain":
                one, two, three = rnd.sample(TOPIC, 3); how, how2, how3 = rnd.sample(PLAINLY, 3); asks.append((None, PLAIN.format(who=who, what=rnd.choice(WHAT + sum(ELSE.values(), [])), topic=one, topic2=two, topic3=three, how=how, how2=how2, how3=how3))); continue
            if kind == "open":
                pack = rnd.choices([*AREA], [26, 26, 12, 16, 24, 5, 5])[0]; games = [w for w in WHAT if "game" in w or "rpg" in w]; area = rnd.choice(AREA[pack].replace("\n", " | ").split(" | "))
                asks.append((None, OPEN.format(who=who, what=rnd.choice(games) if pack == "game" else what, area=area, how=rnd.choice(HOW)))); continue
            if kind == "combo":
                games = [w for w in WHAT if "game" in w or "rpg" in w]; what, what2 = rnd.sample(games if t.pack == "game" else WHAT, 2); who, who2 = rnd.sample(WHO, 2); how, how2 = rnd.sample(SHAPE, 2)
                six = [t, *rnd.sample([x for x in terms if x.pack == t.pack and x != t], 3), *rnd.sample([x for x in terms if x != t and (x.pack == "game") == (t.pack == "game")], 2)]; six = list(dict.fromkeys(six))
                asks.append(([x.name for x in six], COMBO.format(list="\n".join(f"{i + 1}. {x.name}: {x.meaning}" for i, x in enumerate(six)), who=who, who2=who2, what=what, what2=what2, how=how, how2=how2))); continue
            if kind == "named":
                games = [w for w in WHAT if "game" in w or "rpg" in w]; what, what2 = rnd.sample(games if t.pack == "game" else WHAT, 2); how, how2 = rnd.sample(SHAPE, 2)
                asks.append((None, NAMED.format(name=t.plural if rnd.random() < .2 else t.name, what=what, what2=what2, how=how, how2=how2))); continue
            if kind == "ways":
                article = "" if t.kind == "m" else "an " if t.name[0] in "aeiou" else "a "; others = [f'"{n}" ({by[n].meaning})' for n in close.get(t.name, [])]
                what = rnd.choice(ELSE.get(t.pack) or ([w for w in WHAT if "game" in w or "rpg" in w] if t.pack == "game" and rnd.random() < .9 else WHAT)); who = who[0].upper() + who[1:]
                for thing in (True, False, False): asks.append(((t.name, t.carrier.replace("___", "[[{}]]") if thing else "{{{{{}}}}}"), WAYS.format(name=t.name, meaning=t.meaning, article=article, form=AS_THING if thing else AS_WISH, who=who, what=what, angle="; ".join(rnd.sample(ANGLE, 5)), used=used(t), near=f"Do not describe one of these by mistake: {'; '.join(others)}.\n" if others else "")))
                continue
            if kind == "like":
                games = [w for w in WHAT if "game" in w or "rpg" in w]; what, what2 = rnd.sample(games if t.pack == "game" else ELSE.get(t.pack, WHAT), 2); who, who2 = rnd.sample(WHO, 2); how, how2 = rnd.sample(SHAPE, 2)
                article = "" if t.kind == "m" else "an " if t.name[0] in "aeiou" else "a "; others = [f'"{n}" ({by[n].meaning})' for n in close.get(t.name, [])]; shown = [s.split(": ", 1) for s in rnd.sample(SHOWN, 6)]
                asks.append((t.name, LIKE.format(name=t.name, meaning=t.meaning, who=who, who2=who2, what=what, what2=what2, how=how, how2=how2, article=article, used=used(t), shown="\n".join(x for n, x in shown if n != t.name),
                    near=f"Do not describe one of these by mistake: {'; '.join(others)}.\n" if others else ""))); continue
            if t.pack == "game" and "game" not in what and rnd.random() < .9: what = rnd.choice([w for w in WHAT if "game" in w or "rpg" in w])
            article = "" if t.kind == "m" else "an " if t.name[0] in "aeiou" else "a "
            others = [f'"{n}" ({by[n].meaning})' for n in close.get(t.name, [])]
            asks.append((t.name, SAID.format(name=t.name, meaning=t.meaning, who=who, what=what, how=how, article=article, thing=article + t.name, action=f"{t.verb} {article}{t.name}",
                near=f"Do not describe one of these by mistake: {'; '.join(others)}.\n" if others else "", mix=rnd.choice(["[[...]] for about half of them and {{...}} for the rest", "{{...}} for most of them", "[[...]] for most of them"]))))
    from vllm import LLM, SamplingParams
    each = int(os.environ.get("EACH", 1))                               # answers per prompt; they share memory, so several are faster
    llm = LLM(model, max_model_len=1280, gpu_memory_utilization=float(os.environ.get("MEM", .92)), max_num_seqs=int(os.environ.get("SEQS", 160)), max_num_batched_tokens=int(os.environ.get("BATCH", 4096)), enable_prefix_caching=each > 1, kv_cache_memory_bytes=int(float(os.environ.get("KV", 4.5)) * 2**30), seed=seed, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    n, t0 = 0, time.time()
    with out.open("a") as f:
        for a in range(0, len(asks), 1600):                       # saved as it goes
            part = asks[a:a + 1600]; res = llm.chat([[{"role": "user", "content": x}] for _, x in part], SamplingParams(n=each, temperature=1.0, top_p=.95, max_tokens=600), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            for (name, _), r in zip(part, res):
                for line in (l for o in r.outputs for l in o.text.splitlines()):
                    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip().strip('"').strip()
                    if isinstance(name, list): line = re.sub(r"<(/?)(\d)>", lambda m: f"<{m[1]}{name[int(m[2]) - 1] if 0 < int(m[2]) <= len(name) else '?'}>", line)
                    if isinstance(name, tuple):
                        if 2 <= len(line.split()) <= 22 and not re.search(r"[\[\]{}]", line): f.write(f"{name[0]}\t{name[1].format(line[0].lower() + line[1:].rstrip('.'))}\n"); n += 1
                    elif 2 <= len(line.split()) <= 90: f.write(f"{name if isinstance(name, str) else '-'}\t{line}\n"); n += 1
            f.flush(); print(f"{time.time() - t0:.0f}s {a + len(part)}/{len(asks)} prompts, {n} messages", flush=True)


if __name__ == "__main__": main()
