// BERT's uncased WordPiece tokenizer: text in, token ids out. No dependencies, so it runs
// the same in Node and in a Worker.

const PUNCT = /[\p{P}!-/:-@[-`{-~]/u;
const SPLIT = /[^\s\p{P}!-/:-@[-`{-~]+|[\p{P}!-/:-@[-`{-~]/gu;
const CONTROL = /[\u0000�]|(?![\t\n\r])[\p{Cc}\p{Cf}]/gu;
const SPACE = /[\t\n\r\p{Zs}]/gu;
const MARKS = /\p{Mn}/gu;
// The ranges BERT treats as Chinese characters; each one becomes its own word.
const CJK = /[一-鿿㐀-䶿\u{20000}-\u{2A6DF}\u{2A700}-\u{2B73F}\u{2B740}-\u{2B81F}\u{2B820}-\u{2CEAF}豈-﫿\u{2F800}-\u{2FA1F}]/gu;
const MAX_WORD_CHARS = 100;

/** Build a tokenizer from the text of vocab.txt (one token per line; the line number is the id). */
export function createTokenizer(vocabText) {
  const vocab = new Map();
  let id = 0;
  for (const line of vocabText.split("\n")) {
    const token = line.replace(/\r$/, "");
    if (token !== "" || id < vocab.size) vocab.set(token, id);
    id++;
  }
  const need = (t) => {
    const v = vocab.get(t);
    if (v === undefined) throw new Error(`vocabulary has no ${t}`);
    return v;
  };
  const CLS = need("[CLS]"), SEP = need("[SEP]"), UNK = need("[UNK]");

  function wordIds(word, out) {
    const chars = Array.from(word);
    if (chars.length > MAX_WORD_CHARS) { out.push(UNK); return; }
    const pieces = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length, found;
      while (start < end) {
        const piece = (start > 0 ? "##" : "") + chars.slice(start, end).join("");
        found = vocab.get(piece);
        if (found !== undefined) break;
        end--;
      }
      if (found === undefined) { out.push(UNK); return; }
      pieces.push(found);
      start = end;
    }
    for (const p of pieces) out.push(p);
  }

  /** Token ids for one message, [CLS] first and [SEP] last, cut to maxTokens in total. */
  return function encode(text, maxTokens = 512) {
    const clean = text.replace(CONTROL, "").replace(SPACE, " ").replace(CJK, " $& ")
      .toLowerCase().normalize("NFD").replace(MARKS, "");
    const ids = [CLS];
    const limit = maxTokens - 1;
    for (const word of clean.match(SPLIT) ?? []) {
      if (ids.length >= limit) break;
      if (word.length === 1 && PUNCT.test(word)) {
        ids.push(vocab.get(word) ?? UNK);
      } else {
        wordIds(word, ids);
      }
    }
    if (ids.length > limit) ids.length = limit;
    ids.push(SEP);
    return ids;
  };
}
