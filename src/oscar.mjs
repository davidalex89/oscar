// OSCAR: One Small Classifier, Adversarially Reviewed. Token ids in, one logit per label
// out. The network is the BERT-tiny design (2 layers, 128 wide); the arithmetic runs in
// kernel/kernel.wasm, and this file only lays out memory and calls it in order.
//
// `bin` is model.bin: a short JSON header, then every weight as float32. The word
// embedding table (most of the file) is read in place; the rest of the weights, under
// 2 MB for BERT-tiny, are copied once into the kernel's memory.

const PAGE = 65536;

/**
 * @param {ArrayBuffer} bin       contents of model.bin
 * @param {WebAssembly.Instance} kernel  an instance of kernel.wasm
 * @returns {{ config: object, logits: (ids: number[]) => number[] }}
 *
 * One kernel instance serves one model: a second createModel() on the same instance would
 * write over the first one's weights. model.bin is trusted the way code is. Its header is
 * checked for sizes that do not fit the file, and nothing more.
 */
export function createModel(bin, kernel) {
  const k = kernel.exports;
  const headerBytes = new DataView(bin).getUint32(0, true);
  const { config, tensors } = JSON.parse(new TextDecoder().decode(new Uint8Array(bin, 4, headerBytes)));
  const data = new Float32Array(bin, 4 + headerBytes);
  for (const [name, t] of Object.entries(tensors)) {
    if (!Number.isInteger(t[0]) || !Number.isInteger(t[1]) || t[0] < 0 || t[1] < 1 || t[0] + t[1] > data.length) throw new Error(`model.bin: ${name} does not fit the file`);
  }
  const tensor = (name) => {
    const t = tensors[name];
    if (!t) throw new Error(`model.bin has no ${name}`);
    return data.subarray(t[0], t[0] + t[1]);
  };
  const { hidden: H, heads, layers, ff: FF, maxTokens: T, eps, labels } = config;
  for (const [name, v] of Object.entries({ hidden: H, heads, layers, ff: FF, maxTokens: T, labels, vocab: config.vocab })) {
    if (!Number.isInteger(v) || v < 1 || v > 1e6) throw new Error(`model.bin: config.${name} is not a sensible size`);
  }
  if (H % (4 * heads) !== 0 || FF % 4 !== 0) throw new Error("the kernel needs row lengths that are multiples of four");

  // Plan the kernel's memory: copied weights first, then working space for T tokens.
  let top = (k.heapBase() + 15) & ~15;
  const reserve = (floats) => { const at = top; top += (floats * 4 + 15) & ~15; return at; };
  const copied = [];
  const place = (name) => { const src = tensor(name); const at = reserve(src.length); copied.push([at, src]); return at; };

  const embNorm = { gain: place("bert.embeddings.LayerNorm.weight"), bias: place("bert.embeddings.LayerNorm.bias") };
  const layer = [];
  for (let l = 0; l < layers; l++) {
    const p = `bert.encoder.layer.${l}.`;
    const lin = (n) => ({ w: place(`${p}${n}.weight`), b: place(`${p}${n}.bias`) });
    layer.push({
      q: lin("attention.self.query"), k: lin("attention.self.key"), v: lin("attention.self.value"),
      attOut: lin("attention.output.dense"),
      attNorm: { gain: place(`${p}attention.output.LayerNorm.weight`), bias: place(`${p}attention.output.LayerNorm.bias`) },
      up: lin("intermediate.dense"), down: lin("output.dense"),
      outNorm: { gain: place(`${p}output.LayerNorm.weight`), bias: place(`${p}output.LayerNorm.bias`) },
    });
  }
  const pooler = { w: place("bert.pooler.dense.weight"), b: place("bert.pooler.dense.bias") };
  const classifier = { w: place("classifier.weight"), b: place("classifier.bias") };
  const x = reserve(T * H), q = reserve(T * H), kk = reserve(T * H), v = reserve(T * H);
  const ctx = reserve(T * H), tmp = reserve(T * H), wide = reserve(T * FF), row = reserve(T);
  const pooled = reserve(H), out = reserve(Math.max(labels, 4));

  const short = top - k.memory.buffer.byteLength;
  if (short > 0) k.memory.grow(Math.ceil(short / PAGE));
  const mem = new Float32Array(k.memory.buffer);          // taken after the last grow, so it stays valid
  for (const [at, src] of copied) mem.set(src, at >> 2);

  const words = tensor("bert.embeddings.word_embeddings.weight");
  const positions = tensor("bert.embeddings.position_embeddings.weight");
  const segment = tensor("bert.embeddings.token_type_embeddings.weight").subarray(0, H);
  const x0 = x >> 2;
  if (words.length !== config.vocab * H || positions.length < T * H || tensor("classifier.weight").length !== labels * H) {
    throw new Error("model.bin: the tensors do not match the sizes in its header");
  }

  function logits(ids) {
    const n = ids.length;
    if (n < 1 || n > T) throw new Error(`expected 1 to ${T} token ids, got ${n}`);
    for (let i = 0; i < n; i++) {
      if (!(Number.isInteger(ids[i]) && ids[i] >= 0 && ids[i] < config.vocab)) throw new Error(`token id ${ids[i]} is not in the vocabulary`);
      const w = ids[i] * H, p = i * H, o = x0 + p;
      for (let d = 0; d < H; d++) mem[o + d] = words[w + d] + positions[p + d] + segment[d];
    }
    k.layerNorm(x, n, H, embNorm.gain, embNorm.bias, eps);
    for (const L of layer) {
      k.linear(x, n, H, H, L.q.w, L.q.b, q);
      k.linear(x, n, H, H, L.k.w, L.k.b, kk);
      k.linear(x, n, H, H, L.v.w, L.v.b, v);
      k.attention(q, kk, v, ctx, row, n, H, heads);
      k.linear(ctx, n, H, H, L.attOut.w, L.attOut.b, tmp);
      k.addInPlace(x, tmp, n * H);
      k.layerNorm(x, n, H, L.attNorm.gain, L.attNorm.bias, eps);
      k.linear(x, n, H, FF, L.up.w, L.up.b, wide);
      k.gelu(wide, n * FF);
      k.linear(wide, n, FF, H, L.down.w, L.down.b, tmp);
      k.addInPlace(x, tmp, n * H);
      k.layerNorm(x, n, H, L.outNorm.gain, L.outNorm.bias, eps);
    }
    k.linear(x, 1, H, H, pooler.w, pooler.b, pooled);      // the [CLS] row
    k.tanhInPlace(pooled, H);
    k.linear(pooled, 1, H, labels, classifier.w, classifier.b, out);
    const result = Array.from(mem.subarray(out >> 2, (out >> 2) + labels));
    // A score that is not a number would compare as under any line. Fail loudly instead.
    if (!result.every(Number.isFinite)) throw new Error("the model returned a value that is not a number");
    return result;
  }

  return { config, logits };
}

/** Probability of label 1 from a two-label model's logits. */
export function probabilityOfLabel1(logits) {
  return 1 / (1 + Math.exp(logits[0] - logits[1]));
}

/** A form is assumed to keep the first 5,000 characters of a message. */
export const FORM_LIMIT = 5000;

/**
 * Score a whole message. The model reads 128 tokens at a time, so a longer message is read
 * in overlapping stretches of 126 tokens, each starting 100 further on, until the end of
 * the message, and the stretch that looks most unwanted decides. A pitch can't be hidden
 * behind an innocent opening this way. Returns the label confidences of that stretch,
 * score (confidence it is Bad or Malicious), the number of passes it took, and cut.
 *
 * cut is true when part of the message was not read: it was longer than FORM_LIMIT, it
 * came to more tokens than the limit allows (text made of characters that each unfold
 * into several can do that in far fewer than 5,000 characters), or maxPasses ran out.
 * The score then covers only what was read, and the unread part can hold anything. Decide
 * what a cut message means for your form; turning it away is the safe reading.
 *
 * Each pass costs the same, and the worst message of 5,000 characters takes about 50.
 * maxPasses caps the work for one message.
 */
export function scoreWhole(model, encode, text, { maxPasses = Infinity } = {}) {
  const whole = text.trim();
  const all = encode(whole.slice(0, FORM_LIMIT), FORM_LIMIT + 2), inner = all.slice(1, -1);
  let cut = whole.length > FORM_LIMIT || all.length >= FORM_LIMIT + 2;
  let best = null, passes = 0;
  for (let at = 0; at === 0 || at + 26 < inner.length; at += 100) {
    if (passes >= maxPasses) { cut = true; break; }
    const logits = model.logits([all[0], ...inner.slice(at, at + 126), all[all.length - 1]]);
    const top = Math.max(...logits), exps = logits.map((v) => Math.exp(v - top)), sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    passes++;
    if (!best || probs[2] + probs[3] > best[2] + best[3]) best = probs;
  }
  return { probs: best, score: best[2] + best[3], passes, cut };
}
