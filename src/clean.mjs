// Text clean-up, run on a message before OSCAR scores it. It undoes cheap ways of hiding
// words from a tokenizer while leaving ordinary text alone. Training used a Python version
// that does exactly the same, and both were held to one set of cases.
//
//   const clean = createCleaner(vocabText);   // the model's vocab.txt
//   clean("fr\u200Bee mon-ey")                // "free money"
//
// Steps, in order:
//   1. Unicode compatibility forms folded to plain ones (full-width, maths letters, ligatures).
//   2. Invisible characters removed (zero-width spaces, soft hyphens, direction marks).
//   3. Lookalike Cyrillic and Greek letters turned into the Latin letters they imitate, but
//      only inside a word that also has plain Latin letters. Real Russian or Greek is untouched.
//   4. Runs of four or more single letters split by one space, dot, hyphen, underscore or
//      asterisk are joined: "c.a.s.i.n.o" becomes "casino".
//   5. A word split by a hyphen, underscore, asterisk or middle dot is rejoined when the
//      joined form is a word the model knows, or when one of the pieces is not a word.
//      A word with accented or non-Latin letters in it is left as it is.
//      "ser-vices" becomes "services"; "well-known" stays. Links and addresses are skipped.
// Digits standing in for letters are left alone.

const INVISIBLE = /[\u00AD\u034F\u061C\u115F\u1160\u17B4\u17B5\u180B-\u180E\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFE00-\uFE0F\uFEFF\u{E0000}-\u{E007F}]/gu;
export const LOOKALIKE = {
  "\u0430": "a", "\u0435": "e", "\u043E": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0458": "j", "\u0455": "s", "\u04BB": "h", "\u0501": "d", "\u051B": "q", "\u051D": "w",
  "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041A": "K", "\u041C": "M", "\u041D": "H", "\u041E": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0423": "Y", "\u0406": "I", "\u0408": "J", "\u0405": "S",
  "\u03BF": "o", "\u03B1": "a", "\u03BD": "v", "\u03C1": "p", "\u03B9": "i", "\u03BA": "k", "\u03C4": "t", "\u03C5": "u",
  "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039A": "K", "\u039C": "M", "\u039D": "N", "\u039F": "O", "\u03A1": "P", "\u03A4": "T", "\u03A5": "Y", "\u03A7": "X",
};
const LOOK = Object.keys(LOOKALIKE).join("");
const MIXED_WORD = new RegExp(`[A-Za-z${LOOK}]+`, "g");
const HAS_LOOK = new RegExp(`[${LOOK}]`);
const LOOK_EACH = new RegExp(`[${LOOK}]`, "g");
const LETTER_RUN = /(?<![A-Za-z0-9])(?:[A-Za-z][ .\-_*]){3,}[A-Za-z](?![A-Za-z0-9])/g;
const SPLIT_WORD = /(?<![A-Za-z\u0080-\uFFFF])[A-Za-z]+(?:[-_*\u00B7\u2010][A-Za-z]+)+(?![A-Za-z\u0080-\uFFFF])/g;
// A token with an address, a link or a bare domain (a dot followed by two or more letters) is left alone.
const SKIP = /@|:\/\/|^www\.|[A-Za-z0-9]\.[A-Za-z]{2,}/i;
const PIECE = /[A-Za-z]+|[-_*\u00B7\u2010]/g;

export function createCleaner(vocabText) {
  const words = new Set(vocabText.split("\n").map((w) => w.trim()).filter((w) => w && !w.startsWith("##") && !w.startsWith("[")));
  const known = (w) => words.has(w.toLowerCase());
  function rejoin(match) {
    const parts = match.match(PIECE);
    const whole = parts.filter((_, i) => i % 2 === 0).join("");
    if (known(whole)) return whole;
    let out = "", cur = parts[0];
    for (let i = 1; i < parts.length; i += 2) {
      const sep = parts[i], next = parts[i + 1], joined = cur + next;
      if (known(joined) || (joined.length >= 5 && (!known(cur) || !known(next)))) cur = joined;
      else { out += cur + sep; cur = next; }
    }
    return out + cur;
  }
  return function clean(text) {
    let t = text.normalize("NFKC").replace(INVISIBLE, "");
    t = t.replace(MIXED_WORD, (w) => (/[A-Za-z]/.test(w) && HAS_LOOK.test(w) ? w.replace(LOOK_EACH, (ch) => LOOKALIKE[ch]) : w));
    t = t.replace(LETTER_RUN, (run) => run.replace(/[ .\-_*]/g, ""));
    return t.split(/(\s+)/).map((tok) => (SKIP.test(tok) ? tok : tok.replace(SPLIT_WORD, rejoin))).join("");
  };
}
