// Read the links in a message. Nothing is fetched and nothing is looked up.
//
//   import { readLinks, nudge } from "./links.mjs";
//   const { links, flags, points } = readLinks(message);
//   const adjusted = nudge(oscarScore, points);
//
// readLinks returns facts, not a verdict: every link it found, with the flags that apply to
// it, the flags of the whole message, and their points added up. A link on its own is not a
// reason to refuse a message; nudge() only moves a score that is already at or over a floor.
// The README says what each flag means and how the reader was measured.
//
// The three lists below are plain data. Pass your own in the options, or empty ones.

/** Hosts that only redirect somewhere else. */
export const SHORTENERS = new Set(("bit.ly tinyurl.com t.co goo.gl ow.ly is.gd v.gd buff.ly rebrand.ly cutt.ly shorturl.at tiny.cc rb.gy t.ly " +
  "bl.ink s.id x.co shorte.st adf.ly clck.ru soo.gd snip.ly tr.im cli.gs bit.do su.pr dlvr.it lnkd.in urlz.fr kutt.it shor.by tiny.one " +
  "qr.ae snipurl.com").split(" "));

/** Endings named in the summaries of published phishing reports, read 12/19/2026. This goes out of date. */
export const ENDINGS = new Set("xin bond help win cfd click cyou top xyz shop site mobi".split(" "));

/** Names that phishing hosts borrow. A host may use one only as its own registered name. */
export const BRANDS = new Set(("paypal microsoft netflix facebook instagram whatsapp linkedin dropbox docusign fedex usps coinbase binance " +
  "metamask icloud wellsfargo").split(" "));

/** Points per flag. A flag set to 0 is still reported. The flags at 0 did not pass the rule
 *  fixed before measuring. On the training and dev rows they were as common in good mail as in
 *  unwanted mail (many-links, text-mismatch, odd-port, the two file flags) or too rare to
 *  judge (disguised, lookalike-host, script-link). Give them points if your form differs. */
export const POINTS = {
  "shortener": 1, "punycode-host": 1, "ending": 1, "ip-address": 2, "userinfo": 2, "brand-in-host": 2,
  "disguised": 0, "odd-port": 0, "archive-file": 0, "many-links": 0, "lookalike-host": 0, "program-file": 0, "text-mismatch": 0, "script-link": 0,
};

// Endings a bare host (no scheme, no www, no path) must have to count as a link. Endings
// that are also everyday words are left out, so "the end.in fact" is not a link.
const COMMON = "com|net|org|info|biz|edu|gov|io|xyz|ru|cn|de|uk|fr|nl|eu|ca|au|jp|br";
const NOT_A_NAME = new Set("the a an this that these those of in early late old new big another every any some my your our his her their".split(" "));
const NOT_A_SENDER = new Set("us me them it out here there online site website page more now visit look shop order available found info details".split(" "));
const LABEL = "[\\p{L}\\p{N}](?:[\\p{L}\\p{N}-]*[\\p{L}\\p{N}])?";
const TAIL = "(?::\\d{1,5})?(?:[/?#][^\\s<>\"']*)?";
const SCHEME_URL = /\b(?:https?|ftp):\/\/[^\s<>"'\[\]]+/giu;
const WWW_URL = new RegExp(`(?<![\\p{L}\\p{N}@.-])www\\.${LABEL}(?:\\.${LABEL})+${TAIL}`, "giu");
const BARE_HOST = new RegExp(`(?<![\\p{L}\\p{N}@./-])((?:${LABEL}\\.)+([a-z]{2,24}))(?![\\p{L}\\p{N}@-])(${TAIL})`, "gu");
// A form passes a few thousand characters. The bound keeps a huge input from taking long.
const MOST_READ = 100000;
// How many hosts written in disguise are compared with each link.
const MOST_DISGUISED = 256;
const SECOND_LEVEL = new Set(["co", "com", "org", "net", "ac", "gov", "edu"]);
const ARCHIVE = /\.(zip|rar|7z|gz|tgz|tar|cab|iso|img)$/i;
const PROGRAM = /\.(exe|scr|bat|cmd|msi|apk|jar|vbs|ps1|hta|lnk|dll)$/i;

/** The registered name of a host: its last two parts, or three for endings like co.uk. */
export function registered(host) {
  const parts = host.split(".");
  const three = parts.length >= 3 && parts.at(-1).length === 2 && SECOND_LEVEL.has(parts.at(-2));
  return parts.slice(three ? -3 : -2).join(".");
}

function parse(raw) {
  const m = /^([a-z][a-z0-9+.-]*):\/\/(.*)$/isu.exec(raw);
  const rest = m ? m[2] : raw;
  const cut = rest.search(/[/?#]/);
  let authority = cut < 0 ? rest : rest.slice(0, cut), userinfo = "", port = "";
  const at = authority.lastIndexOf("@");
  if (at >= 0) { userinfo = authority.slice(0, at); authority = authority.slice(at + 1); }
  const pm = /^(\[[^\]]+\]|[^:]*):(\d{1,5})$/.exec(authority);
  if (pm) { authority = pm[1]; port = pm[2]; }
  return { scheme: m ? m[1].toLowerCase() : "", userinfo, port, host: authority.toLowerCase().replace(/\.$/, ""), path: (cut < 0 ? "" : rest.slice(cut)).split(/[?#]/)[0] };
}

/** Undo the usual ways of writing a link so that it does not look like one. Returns the
 *  text and the hosts that were written that way. */
function undisguise(text) {
  const hosts = [];
  const note = (host) => { hosts.push(host.toLowerCase()); return host; };
  let t = text.replace(/\bhxxp(s?):\/\/([^\s/<>"']+)/giu, (_, s, host) => `http${s}://${note(host.replace(/\[\.\]|\(\.\)|\{\.\}/g, "."))}`);
  // "name at host dot com" is a person hiding an email address from harvesters, not a link.
  // "find us at host dot com" is still a link: the word before "at" is not a name.
  const address = (all, at) => {
    const lead = t.slice(Math.max(0, at - 24), at);
    if (/(?:@|[\[({]\s*(?:at|@)\s*[\])}])\s*$/i.test(lead)) return true;
    const m = /([\p{L}\p{N}._-]+)\s+at\s*$/iu.exec(lead);
    return m !== null && !NOT_A_SENDER.has(m[1].toLowerCase());
  };
  for (let i = 0; i < 4; i++) {
    const before = t;
    t = t.replace(/(?<![\p{L}\p{N}-])([\p{L}\p{N}-]{2,})\s*[\[({]\s*(?:\.|dot)\s*[\])}]\s*([\p{L}\p{N}-]{2,})/giu, (all, a, b, at) => address(all, at) ? all : note(`${a}.${b}`));
    t = t.replace(new RegExp(`(?<![a-z0-9-])([a-z0-9-]{2,})\\s+(dot)\\s+(${COMMON})\\b`, "gi"),
      (all, a, dot, b, at) => NOT_A_NAME.has(a.toLowerCase()) || (dot !== "dot" && dot !== "DOT") || (b !== b.toLowerCase() && b !== b.toUpperCase()) || address(all, at) ? all : note(`${a}.${b.toLowerCase()}`));
    t = t.replace(new RegExp(`(?<![A-Za-z0-9-])([A-Za-z0-9-]{3,})\\s+\\.\\s+(${COMMON})\\b`, "g"), (all, a, b, at) => address(all, at) ? all : note(`${a}.${b}`));
    if (t === before) break;
  }
  return { text: t, hosts };
}

// Punctuation that ends a sentence, not a link. Taken off from the end in one pass.
const TRAILING = new Set([...".,;:!?)]}'\"", String.fromCharCode(0xBB)]);
const trim = (url) => { let end = url.length; while (end > 0 && TRAILING.has(url[end - 1])) end--; return url.slice(0, end); };

/** Every `<...>` run replaced by a space, as /<[^>]+>/g would, in one pass over the text. */
function stripTags(s) {
  let out = "", at = 0;
  while (at < s.length) {
    const open = s.indexOf("<", at);
    if (open < 0) break;
    const close = s.indexOf(">", open + 1);
    if (close < 0) break;
    if (close === open + 1) { out += s.slice(at, close); at = close; continue; }      // "<>" is not a tag
    out += s.slice(at, open) + " ";
    at = close + 1;
  }
  return out + s.slice(at);
}

/**
 * Marked-up links: an opening tag, then everything up to the first closing tag. Written as
 * a loop because the same thing as one pattern takes time that grows with the square of the
 * input when the text is full of opening tags that are never closed. Once a search for a
 * tag's end or for a closing tag has failed, no later one can succeed, so the loop stops.
 *   opener  finds where a tag starts       end     the character that ends the tag
 *   tag     checks the opening tag and returns [, address], or null
 *   closer  finds the closing tag          nested  a failed tag may hold another opener
 */
function takePairs(t, found, { opener, end, tag, closer, nested, pick }) {
  const out = [];
  let done = 0, tagEnd = -1;
  opener.lastIndex = 0;
  for (let m; (m = opener.exec(t)); ) {
    const start = m.index, from = start + m[0].length;
    if (tagEnd < from) tagEnd = t.indexOf(end, from);
    if (tagEnd < 0) break;
    const inTag = tag(t, start, from, tagEnd);
    if (!inTag) { opener.lastIndex = nested ? from : tagEnd + 1; continue; }
    closer.lastIndex = tagEnd + 1;
    const c = closer.exec(t);
    if (!c) break;
    const stop = c.index + c[0].length;
    found.push(pick(inTag, t.slice(tagEnd + 1, c.index)));
    out.push(t.slice(done, start), " ".repeat(stop - start));
    done = stop;
    opener.lastIndex = stop;
  }
  return out.length ? out.join("") + t.slice(done) : t;
}
const ANCHOR_TAG = /^<a\s[^>]*?href\s*=\s*["']?([^"'\s>]+)["']?[^>]*>$/iu;
/** The address in [url=...]: what /^["']?([^\]"']+)["']?$/ would take from the tag's inside.
 *  The place of the next quote mark is remembered between tags, so many openers that
 *  share one far-off "]" are each settled without reading the stretch again. */
function bbcodeTag() {
  const QUOTE = /["']/g;
  let quote = -1;
  return (t, start, from, tagEnd) => {
    const a = from + (t[from] === '"' || t[from] === "'" ? 1 : 0);
    if (quote < a) { QUOTE.lastIndex = a; const m = QUOTE.exec(t); quote = m ? m.index : Infinity; }
    const stop = quote < tagEnd ? quote : tagEnd;
    if (stop === a || (quote < tagEnd && quote !== tagEnd - 1)) return null;
    return [null, t.slice(a, stop)];
  };
}
const COMMON_ENDING = new RegExp(`^(${COMMON})$`);

/** Every link in the text, each as { url, text } where text is the visible text of a
 *  marked-up link. A stretch already taken by one pattern is blanked for the next. */
function find(text) {
  const found = [];
  let t = text;
  const take = (pattern, pick) => { t = t.replace(pattern, (...m) => { const got = pick(m); if (got) found.push(got); return got ? " ".repeat(m[0].length) : m[0]; }); };
  t = takePairs(t, found, { opener: /<a\s/giu, end: ">", tag: (s, start, from, tagEnd) => ANCHOR_TAG.exec(s.slice(start, tagEnd + 1)), closer: /<\/a\s*>/giu,
    nested: false, pick: (m, shown) => ({ url: m[1], text: stripTags(shown) }) });
  t = takePairs(t, found, { opener: /\[url=/giu, end: "]", tag: bbcodeTag(), closer: /\[\/url\]/giu,
    nested: true, pick: (m, shown) => ({ url: m[1], text: shown }) });
  take(/\[url\]([^\[]+)\[\/url\]/giu, (m) => ({ url: m[1].trim() }));
  take(/\[([^\]\n]{1,200})\]\(\s*((?:https?:\/\/|www\.)[^)\s]{1,2000})\s*\)/giu, (m) => ({ url: m[2], text: m[1] }));
  take(/(?<![\p{L}\p{N}])(?:javascript:|data:text\/html)[^\s<>"']+/giu, (m) => ({ url: m[0] }));
  take(SCHEME_URL, (m) => ({ url: trim(m[0]) }));
  take(WWW_URL, (m) => ({ url: trim(m[0]) }));
  take(BARE_HOST, (m) => (m[3] && /[/?#]/.test(m[3])) || COMMON_ENDING.test(m[2]) ? { url: trim(m[0]) } : null);
  return found;
}

/**
 * The links in a message and what can be said about them without following them.
 * @param {string} message
 * @param {{ shorteners?: Set<string>, endings?: Set<string>, brands?: Set<string>, points?: Record<string, number> }} [options]
 * @returns {{ links: { url: string, host: string, flags: string[] }[], flags: string[], points: number }}
 */
export function readLinks(message, options = {}) {
  const shorteners = options.shorteners ?? SHORTENERS, endings = options.endings ?? ENDINGS, brands = options.brands ?? BRANDS;
  const worth = { ...POINTS, ...(options.points ?? {}) };
  const { text, hosts } = undisguise(String(message ?? "").slice(0, MOST_READ).normalize("NFKC").slice(0, MOST_READ).replace(/[\u00AD\u200B-\u200F\u2060\uFEFF]/g, ""));
  const disguised = [...new Set(hosts)].slice(0, MOST_DISGUISED);
  const links = [], seen = new Set();
  for (const { url, text: shown } of find(text)) {
    const flags = new Set();
    if (/^(javascript:|data:text\/html)/i.test(url)) {
      flags.add("script-link");
      links.push({ url, host: "", flags: [...flags] });
      continue;
    }
    const p = parse(url);
    // text run on straight after the ending in another script is not part of the host
    const host = p.host.replace(/^www\./, "").replace(/(\.[a-z]{2,24})[^\x00-\x7F].*$/, "$1");
    if (!host || !/[.\]]/.test(host) && !/^\d+$|^0x[0-9a-f]+$/.test(host)) continue;
    const id = host + p.path.toLowerCase();
    if (seen.has(id)) continue;
    seen.add(id);
    const parts = host.split(".");
    if (shorteners.has(host) || shorteners.has(registered(host))) flags.add("shortener");
    const numeric = /^\d{1,3}(\.\d{1,3}){3}$/.test(host) || /^\[[0-9a-f:.]+\]$/.test(host) || /^\d{8,10}$|^0x[0-9a-f]+$/.test(host);
    // an address on the reader's own machine or network is what a person asking for help quotes
    if (numeric && !/^(127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|0\.)/.test(host)) flags.add("ip-address");
    else if (!numeric) {
      if (endings.has(parts.at(-1))) flags.add("ending");
      const own = registered(host).split(".")[0];
      if (parts.flatMap((part) => part.split("-")).some((word) => brands.has(word)) && !brands.has(own)) flags.add("brand-in-host");
    }
    if (p.userinfo && p.scheme) flags.add("userinfo");
    if (parts.some((part) => /[a-z]/.test(part) && /[\u0370-\u03FF\u0400-\u04FF]/.test(part))) flags.add("lookalike-host");
    if (parts.some((part) => part.startsWith("xn--"))) flags.add("punycode-host");
    if (p.port && p.port !== "80" && p.port !== "443") flags.add("odd-port");
    if (ARCHIVE.test(p.path)) flags.add("archive-file");
    if (PROGRAM.test(p.path)) flags.add("program-file");
    if (disguised.some((d) => p.host.includes(d) || d.includes(host))) flags.add("disguised");
    if (shown) {
      const named = find(undisguise(shown).text)[0];
      const there = named && parse(named.url).host.replace(/^www\./, "");
      if (there && registered(there) !== registered(host)) flags.add("text-mismatch");
    }
    links.push({ url, host, flags: [...flags].sort() });
  }
  const all = new Set(links.flatMap((l) => l.flags));
  if (links.length >= 4) all.add("many-links");
  const flags = [...all].sort();
  return { links, flags, points: flags.reduce((sum, f) => sum + (worth[f] ?? 0), 0) };
}

/**
 * Raise a score that is already at or over the floor: each point halves its distance to 1.
 * A score under the floor, or a message with no points, is returned unchanged.
 */
export function nudge(score, points, { floor = 0.7, most = 3 } = {}) {
  if (!(points > 0) || score < floor) return score;
  return 1 - (1 - score) * 0.5 ** Math.min(points, most);
}
