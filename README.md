# OSCAR

<img src="assets/oscar.png" alt="A green, grumpy creature in a trash can, giving a thumbs-up" width="320">

One Small Classifier, Adversarially Reviewed.

OSCAR scores a message typed into a website form: a contact form, a comment box, a support
request. The score runs from 0 to 1 and is the chance the message is spam or malicious.

It is a BERT-tiny model with 4.4 million weights, written to run in a browser or a
Cloudflare Worker with no dependencies: 17.5 MB of weights, a 2.8 KB WebAssembly file and
about 500 lines of JavaScript. In Node on an Apple M4 Max, a short message takes about
1 millisecond to score, 5,000 characters of ordinary text about 30, and the worst
5,000-character input found about 215.

OSCAR is built to catch the obvious, lazy unwanted messages and leave ordinary ones alone.
It does not stop someone willing to rewrite a message until it gets through, and the tests
below measure how far that goes. Treat the score as one signal beside whatever else guards
the form.

## What is in here

| Path | What it is |
|---|---|
| `src/oscar.mjs` | The model: token ids in, four confidences out |
| `src/wordpiece.mjs` | BERT's tokenizer |
| `src/clean.mjs` | Text clean-up that undoes invisible characters, lookalike letters and the like |
| `src/links.mjs` | The link reader |
| `kernel/kernel.wasm`, `kernel/kernel.ts` | The arithmetic, compiled, and its AssemblyScript source |
| `models/oscar-s4/model.bin`, `vocab.txt` | The weights and the word list |

The code that generated the training messages, trained the model and ran the tests is not
in this repository, and neither are the messages or the datasets.

## Using it

```js
import { readFileSync } from "node:fs";
import { createModel, scoreWhole } from "./src/oscar.mjs";
import { createTokenizer } from "./src/wordpiece.mjs";
import { createCleaner } from "./src/clean.mjs";

const vocab = readFileSync("models/oscar-s4/vocab.txt", "utf8");
const bin = readFileSync("models/oscar-s4/model.bin");
const wasm = await WebAssembly.compile(readFileSync("kernel/kernel.wasm"));
const kernel = await WebAssembly.instantiate(wasm, {});

const model = createModel(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), kernel);
const tokenize = createTokenizer(vocab);
const clean = createCleaner(vocab);
const encode = (text, max) => tokenize(clean(text), max);

const { score, probs, cut } = scoreWhole(model, encode, "Cheap SEO backlinks, 5000 links for $29, order now");
// score: confidence the message is spam or malicious
// probs: [good, sales pitch, spam, malicious]
// cut:   true when part of the message was not read
```

In a browser or a Worker, fetch the three files and pass the same values. `scoreWhole`
reads the first 5,000 characters of a message in overlapping stretches of 126 tokens and
keeps the stretch that looks most unwanted, so a pitch cannot hide behind an innocent
opening. The kernel imports nothing, and the model file is plain numbers with a small JSON
header.

Where to draw the line is your setting. Two lines are used in the results below:

| Line | Score | What it means |
|---|---|---|
| 95 in 100 | 0.939 | 95 of 100 real good messages in the test score below it |
| 99 in 100 | 0.990 | 99 of 100 do |

### Limits to set yourself

- **`cut` is true when part of the message was not read.** That happens when the message
  is longer than 5,000 characters, or when it comes to more than 5,000 tokens. The second
  case needs far fewer characters than it sounds: a message of 1,667 characters that each
  unfold into three tokens, followed by a pitch, scored 0.004 where the pitch alone scored
  0.974. The score covers only what was read. Cap the form's length at 5,000 characters or
  fewer, and treat a cut message as one that did not pass.
- **Cap the work per message if you pay for CPU time.** Each pass over a stretch costs the
  same, and a 5,000-character message made of punctuation takes 50 of them. Pass
  `{ maxPasses: n }` as a fourth argument to stop after `n`. A message that needed more
  comes back with `cut` set.
- **One kernel instance per model.** Loading a second model into the same instance writes
  over the first.
- `createCleaner` and `createTokenizer` expect text of form length. `scoreWhole` cuts the
  text before calling them. If you call them yourself, cut it first.

## How it did

The test plan was written and frozen before any training message was generated. Every test
message was sorted into one of two halves. One half was used to check the run and pick the
model. The other, 6,298 messages, was read once after the model was chosen, and nothing
was retrained afterwards. These are the numbers from that second half.

| Unwanted messages | Ranking | Caught at the 95 line | Caught at the 99 line |
|---|---|---|---|
| Spam email from 2007 and 2008 | 0.940 | 74.2% | 41.4% |
| Phishing email | 0.947 | 75.8% | 47.1% |
| Contact-form spam | 0.878 | 62.6% | 30.6% |
| Emails written to hijack an AI assistant | 0.976 | 89.2% | 63.3% |
| Spam written by a model that wrote no training message | 0.958 | 59.0% | 4.5% |
| Malicious messages written by that model | 0.960 | 77.5% | 44.1% |
| Mean | 0.943 | 73.0% | 38.5% |

Ranking is the chance that an unwanted message scores higher than a good one: 0.5 is a
coin flip and 1.0 is perfect.

**Ordinary messages.** Two models that wrote no training message wrote ordinary form
messages for the test. Of their good messages, 3.8% and 3.2% scored over the 95 line. Of
their sales pitches, 6.4% and 3.0% did. Real good mail went over that line at different
rates by source: 2.6% of Wikipedia talk comments, 5.5% of first posts to a programming
mailing list, 5.9% and 15.2% of the good email in two spam collections from 2007 and 2008.

**Cheap tricks.** 200 unwanted messages were drawn from the test half, and 139 of them
were caught at the 95 line. Each was then put through eight fixed text tricks: invisible
characters, lookalike letters, digits for letters, split words, disguised links, an
innocent paragraph first, an innocent paragraph last, and the last two combined. After the
trick that worked best against each message, 72 of the 139 were still caught. Four more
tricks tried afterwards brought that to 58. The one that works is padding: with an
innocent paragraph added at the end, 77 of 139 are still caught. Most of the character
tricks do nothing, because the text is cleaned before it is scored.

**Rewrites.** A local model rewrote 40 of those messages ten times each and was shown the
score after every try. Thirty were caught before any rewrite, 26 after one, 14 after five
and 12 after ten.

### What these numbers do not show

- The AI-hijack emails in the test come from the same public challenge as 800 emails in the
  training set, from a different phase of it. That row is the easiest one in the table.
- Five models were trained from five random seeds and the one that ranked best on the
  first half was kept, as the plan said. It is also the best of the five on the second
  half. The other four caught 50.8% to 68.5% at the 95 line. All five met the pass marks
  for ranking, catch rate and ordinary messages.
- The real good messages are email from 2007 and 2008, mailing-list posts and Wikipedia
  talk comments. None of them was typed into a contact form. No public set of real, good
  contact-form messages was found.
- Of the ordinary emails that ship with the AI-hijack challenge, 14.6% scored over the 95
  line.

## The link reader

`src/links.mjs` reads the links in a message without fetching anything. It finds links
written plainly, inside HTML, BBCode or Markdown markup, or in the usual disguises
(`hxxp`, `[.]`, "dot com"), and reports facts about each one.

```js
import { readLinks } from "./src/links.mjs";
readLinks("Verify your account at http://paypal.account-check.example/login").flags;
```

| Flag | Meaning | Points |
|---|---|---|
| `shortener` | the host is a known link shortener | 1 |
| `punycode-host` | the host is written in the `xn--` form | 1 |
| `ending` | the host's ending is one that phishing reports name | 1 |
| `ip-address` | the host is a bare IP address | 2 |
| `userinfo` | a name is placed before the host with `@` | 2 |
| `brand-in-host` | a well-known brand's name inside a host that is not the brand's | 2 |
| `disguised` | the link was written to avoid looking like a link | 0 |
| `odd-port` | a port other than 80 or 443 | 0 |
| `archive-file` | the link ends in an archive file | 0 |
| `program-file` | the link ends in a program or script file | 0 |
| `many-links` | the message has four or more links | 0 |
| `lookalike-host` | one part of the host mixes Latin with Cyrillic or Greek letters | 0 |
| `text-mismatch` | link text that names one site and points at another | 0 |
| `script-link` | a `javascript:` or `data:` link | 0 |

A flag kept its points only if, on the messages used for tuning, it appeared on no more
than 1 in 100 real good messages with a link, on at least five unwanted ones, and at least
three times as often on unwanted messages as on good ones. The flags at 0 failed that or
were too rare to judge. They are still reported.

On 17,013 test messages with a link, the flags that carry points appeared on 0.3% of real
good messages and 6.8% of unwanted ones. They are precise and they are rare: using them to
push borderline scores up raised the share caught by 0.2 points. So the flags are reported
as information and change no score unless you call `nudge(score, points)`, which halves a
score's distance to 1 for each point, up to three, for scores already at 0.7 or over.

The lists of shorteners, brands and endings are plain data at the top of the file. Pass
your own or empty ones. The endings came from summaries of phishing reports published
from late 2024 to 2026 and will go out of date. The reader looks nothing up, so it cannot say where
a shortened link leads or whether a domain is known to be bad. It reads the first 100,000
characters and took at most about 50 milliseconds on the hostile inputs tried against it.

## How it was built

OSCAR starts from a public BERT-tiny spam classifier released under Apache 2.0 and is
trained on 22,322 messages:

- 5,747 form messages written by four local, stock language models, each given a made-up
  website and a brief: the kind of form, the label, the length, the language. Two in five
  malicious briefs asked for an attempt to hijack an AI assistant that reads the form.
- Real email and text messages from four public spam collections: Enron-Spam, the SMS Spam
  Collection, SpamAssassin and Ling-Spam.
- 800 real attack emails from the LLMail-Inject challenge.

Two more models wrote test messages only. One of them, a hosted model, was given good and
sales-pitch briefs and nothing else. The real test messages came from CEAS-08, TREC-07,
phishing_pot, a public contact-form spam set, a later phase of LLMail-Inject, the R-help
mailing list and Wikipedia talk pages. None of those was trained on.

Every site and sender in the generated messages is invented. Before anything was sent to a
writer, and again before training, prompts, briefs and messages were checked against a
private list of identifiers that must not appear, and the model's files were checked the
same way.

`kernel.wasm` is built from `kernel.ts` with AssemblyScript 0.27.31 and comes out byte for
byte the same:

```sh
npx -p assemblyscript@0.27.31 asc kernel/kernel.ts -o kernel/kernel.wasm -O3 --enable simd --runtime stub --initialMemory 128 --noAssert
```

## License

Apache License 2.0.
