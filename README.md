# Jargon Sans

[Try the playground](https://www.parthjadhav.com/jargon-sans) · [Watch six examples in 32 seconds](https://www.parthjadhav.com/jargon-sans#demo)

[![Jargon Sans demo](site/poster.png)](https://www.parthjadhav.com/jargon-sans#demo)

Jargon Sans suggests technical terms above your words. Type “Wait until I stop typing.” and **debounce** appears over the phrase. Your words stay editable and copy normally.

It knows 1,349 English terms from software, AI prompting, games, data and media. A small neural network is compiled into OpenType rules. The letters are [Geist](https://github.com/vercel/geist-font).

## Try it

Type in the [playground](https://www.parthjadhav.com/jargon-sans), select an example or shuffle the dictionary to find a new term. Notes use Balanced matching. The playground processes your text locally and does not store drafts.

## Use it

Download the [desktop font](https://www.parthjadhav.com/jargon-sans/JargonSans.ttf) or [webfont](https://www.parthjadhav.com/jargon-sans/JargonSans.woff2). The original v0.1.0 release predates the notes-only design.

```css
@font-face {
  font-family: "Jargon Sans";
  src: url("JargonSans.woff2") format("woff2");
  font-weight: 100 900;
}
textarea {
  font-family: "Jargon Sans", sans-serif;
  font-variant-ligatures: contextual;
  letter-spacing: 0;
  line-height: 2;
}
```

To use CSS imports, build the local [npm package](npm/README.md) with the commands below.

## Results and limits

The [frozen reader report](dist/accuracy.json) covers 400 English requests written by two AI writers (Claude). Sets `g` and `h` stayed separate until training and model selection were complete. Before scoring, we used the reference term names alone to register equivalent names such as “fine-tune” and “fine-tuning”. These scores measure term choice. They do not measure grammar, preservation of every detail or performance on real users’ prompts.

The 300 requests that needed edits contained 357 intended concepts. The dictionary covered 329 of them. A request can have several correct matches and extra suggestions. The final column counts a separate set of 100 requests that needed no edits.

| Setting | Intended concepts found | Extra or incorrect suggestions on the 300 requests | Ordinary requests flagged |
|---|---:|---:|---:|
| Fewer | 203/357 (57%) | 20 | 1/100 |
| Balanced (default) | 226/357 (63%) | 40 | 8/100 |
| More | 240/357 (67%) | 59 | 18/100 |

On the development sets, Balanced found 846 of 1,160 concepts across sets `a` through `f`. It identified the right term for 70.7% of 1,292 short descriptions and 42.7% of 646 harder prompts. In separate samples of ordinary text, it made 2.54 suggestions per 1,000 words of web text, 0.71 in the Brown corpus and 3.91 in ready-made ChatGPT prompts.

- **Copying gives the original words.** The annotation is a drawing and may miss important details.
- **Keep letter spacing at zero.** Extra spacing can disable contextual alternates.
- **Browser support.** Tested in Chromium 161 (HarfBuzz and HarfRust) and Firefox 162. Safari and design apps are untested.
- **Work per text.** A text engine can leave words unchanged if it runs out of shaping time or operations. HarfBuzz and HarfRust agreed on 7,000 test texts. None exceeded the strict HarfBuzz operation budget. The most expensive used 96.5% of it.
- **Line breaks.** Some apps shape lines separately, which can interrupt a note. The playground reads each full input line and aligns its notes to the visible text.

## How it reads

`build/net.py` is the whole network in plain Python, in the whole numbers the font uses. `build/compiler.py` turns it into lookups. The tests check that both give the same text, letter for letter.

1. **Words.** An invisible row of helper glyphs goes in front of every word. One of them learns which word follows, out of the spellings in `data/vocab.json`.
2. **Finder.** 32 memories, each a number from -7 to 7, run along the text, half of them backwards. Every word changes them. What they say adds up to three counters per word: does a description start here, does it go on, is it an action? Every sentence is read on its own. If nothing starts in a sentence, a second look accepts a faint start.
3. **Namer.** Every word of a description, and up to 20 words before it and 14 after it, adds points to or takes points from the terms. The 20 most common words ("the", "to", "it") are skipped. To save work, 16 areas are scored first, then the 144 topics in the likely areas, then the terms of the likely topics. The best term wins if it has enough points. Otherwise your words stay.
4. **Drawing.** A zero-width glyph draws the term above the phrase. The original letters stay in place with blue underlines. The browser playground reads the same annotation and underline glyphs with HarfBuzz, then draws them over a native textarea.

The build also produces an internal `dist/reader.ttf` with expanded term spellings for training diagnostics, scoring and regression tests. Its checksum identifies the reader in the frozen report. Only the annotated font ships in the downloads.

The trick that makes this possible: a nested lookup may change a glyph just after the ones its rule matched. That way a number can be read in one row and written into the next, and travel along the sentence.

## How it was trained

The training pipeline distills two language models into integer scores the font can evaluate. The meaning of each term is in `lexicon/`. Claude wrote the evaluation requests separately. They are now in `data/real/`. No evaluation file supplies training examples. The short descriptions in `data/blind.tsv` and the harder prompts in `data/exam.tsv` were used in model selection, so their scores are development results.

1. **Generate requests.** Local models wrote short descriptions, whole messages, requests about several concepts at once, and ordinary software tasks. The main writer was Gemma 4 12B. The later rounds asked for different wording and avoided the most familiar clues.
2. **Check labels.** Early readers trained on one half of the examples and judged the other half. For the expansion, a panel of earlier readers checked new phrasing. The combined pool contains 633,206 marked examples before the train and validation split. It includes 78,828 examples from the batch targeting multiple concepts. Separately, the panel retained 75,632 ordinary requests from the new batch as examples to leave alone.
3. **Train readers.** BGE Base and ModernBERT Large each trained for 20,000 updates of 32 mixed messages. They estimated where a description begins and ends, whether it describes an action and which term fits.
4. **Train the font.** The two readers supplied probabilities for 800,000 mixed training texts and a separate 12,000 validation texts. The small network learned to locate candidate descriptions and score terms. Four sets of scoring weights are averaged before compilation. Only the resulting OpenType rules ship in the font.

The public repo ships the trained weights, vocabulary, test examples, and training code in `train/`. The full generation corpus, raw chat logs, third-party corpora and training checkpoints stay out of the repository. Rebuilding the font needs no GPU or training data. The local training workspace also uses [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY). Chat data and teacher checkpoints are excluded from the font and the playground.

## Build

```sh
uv venv && uv pip install -r requirements.txt
source .venv/bin/activate
python -m playwright install chromium firefox
python -m build            # lexicon/ + data/net.npz + data/vocab.json -> dist/
python -m build.site       # refresh site/
python -m build.offline    # bundle the offline playground
python -m tests.run        # the font: agreement with the network, accuracy, false changes, speed
python -m tests.page       # the page and the shapers, in real browsers
python -m tests.offline    # notes, Unicode, dictionary filters and downloads
python -m build.package    # assemble and verify dist/JargonSans.zip
python -m build.pages      # static direct-upload ZIP for Cloudflare Pages
cd npm && npm pack         # CSS and WOFF2 for bundlers
```

| Tool | What it answers |
|---|---|
| `python -m tools.wild < sentences.txt` | What does the font draw? |
| `python -m tools.explain "add a note that goes away"` | Which words did it find, and which points did each word give? |
| `python -m tools.trace "sentence"` | What does each lookup do? |
| `python -m tools.alarms prompts` | What does it change in ordinary text? |

The public test run skips timings and checks requiring external corpora. Browser tests use generated examples when the external prompts are absent. The site builder checks the sentences in `data/dictionary.json` against the font. It searches the local generation corpus only for terms missing from that file.

## Contributing

For a missed or incorrect substitution, include a short invented input, what you expected, the output, browser and sensitivity. Please leave private prompts out of reports. Add regression cases to `tests/sentences.tsv` and run `python -m tests.run sentences`.

## Add a term

1. Add a line to `lexicon/<pack>.txt`: `term | n, m or a | sentence with ___ | what it means`. The kind says whether it takes "a" (`n`), takes no article (`m`) or is an adjective (`a`). If the term has a verb of its own, add it to `lexicon/actions.txt`.
2. Write messages for it: `tools/write.py` (needs vLLM and a GPU). `train/near.py` first lists the terms it could be mixed up with.
3. Train (`train/requirements.txt`), in this order. The top of each file has the arguments.

   | Script | What it does |
   |---|---|
   | `train/chat.py` | fetches the real chat messages |
   | `train/check.py` | sorts the written messages into agreed and doubtful |
   | `train/suggest.py`, `tools/label.py` | short lists of terms, and Gemma's choice from them |
   | `train/teach.py` | trains the reader, then lets it read mixed texts |
   | `train/run.py` | trains the network of the font |
   | `train/ship.py` | writes `data/net.npz` and `data/vocab.json` |

   Then build and test.

Renaming a term or changing its meaning text needs no training, but the names in `data/net.npz` have to match.

`data/real/` holds requests to tune with. Keep some that nobody has looked at in `data/sealed/`, score them once at the end with `python -m tests.report g h` (substitute fresh set names), then move them to `data/real/`. Rebuild the site and offline page after scoring. The bundle only includes a report whose reader checksum matches the build.

## Shaper limits, for anyone changing the compiler

- **Work per text.** HarfBuzz stops shaping when a text costs too much, and the text then appears plain. Every glyph a rule has to step over counts. That is why terms are scored by topic, and why a "wall" stands behind every token.
- **Letters.** Never merge or delete a letter while the network runs, and leave swept letters in place as glyphs without width. Browsers use them to wrap lines and to place the cursor. `lookup_draw` explains which places are marked as safe to cut, and why typing depends on it.
- **Work per font.** HarfRust allows about 134 million steps to load all lookups and drops the rest without an error. This font uses about 58% of that. The `large` option of `sets2` keeps it down.
- `tools/limits/` measures how close a font comes to both limits: `setup.sh DIR` builds the two meters, `check.sh DIR FONT LINES` prints the shares.
- `tests/heavy.txt` holds expensive real sentences. `tests/page.py` checks them in all three engines.

## Credits and license

The font is under the SIL Open Font License 1.1 (`sources/OFL.txt`), based on Geist, copyright 2026 The Geist Project Authors. The page includes [harfbuzzjs](https://github.com/harfbuzz/harfbuzzjs) (MIT). False changes are measured on [awesome-chatgpt-prompts](https://github.com/f/awesome-chatgpt-prompts) and on the Brown and Web Text corpora from [NLTK](https://www.nltk.org/nltk_data/), kept locally in `data/negative/` and excluded from this repository.

The idea of a font that corrects or reads what you type comes from Geist Auto, Geist Mono Highlight and Slop Sans.
