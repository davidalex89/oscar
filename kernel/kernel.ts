// OSCAR's kernel: the arithmetic a small transformer classifier spends its time in,
// compiled to WebAssembly.
//
// AssemblyScript, built with the command in the README. Everything works on float32 arrays
// that the caller has placed in this module's memory; every argument is a byte offset
// into that memory or a count. Nothing here allocates. All row lengths are multiples of
// four (128, 512, 64 for BERT-tiny), which the four-at-a-time loops rely on.

/** First byte the caller may use. */
export function heapBase(): usize {
  return __heap_base;
}

/** Sum of a[i] * b[i] over `bytes` bytes of float32, four pairs per step. */
// @ts-ignore: decorator
@inline
function dot(a: usize, b: usize, bytes: usize): f32 {
  let acc0 = f32x4.splat(0);
  let acc1 = f32x4.splat(0);
  let k: usize = 0;
  for (; k + 32 <= bytes; k += 32) {
    acc0 = f32x4.add(acc0, f32x4.mul(v128.load(a + k), v128.load(b + k)));
    acc1 = f32x4.add(acc1, f32x4.mul(v128.load(a + k + 16), v128.load(b + k + 16)));
  }
  for (; k < bytes; k += 16) {
    acc0 = f32x4.add(acc0, f32x4.mul(v128.load(a + k), v128.load(b + k)));
  }
  const s = f32x4.add(acc0, acc1);
  return f32x4.extract_lane(s, 0) + f32x4.extract_lane(s, 1) + f32x4.extract_lane(s, 2) + f32x4.extract_lane(s, 3);
}

/** out[n, outDim] = x[n, inDim] · wᵀ + b, with w stored as [outDim, inDim]. */
export function linear(x: usize, n: i32, inDim: i32, outDim: i32, w: usize, b: usize, out: usize): void {
  const inBytes = <usize>inDim << 2;
  const outBytes = <usize>outDim << 2;
  for (let i = 0; i < n; i++) {
    const xr = x + <usize>i * inBytes;
    const or = out + <usize>i * outBytes;
    for (let o = 0; o < outDim; o++) {
      store<f32>(or + (<usize>o << 2), dot(xr, w + <usize>o * inBytes, inBytes) + load<f32>(b + (<usize>o << 2)));
    }
  }
}

/**
 * Self-attention for one sequence with no padding. q, k, v and ctx are [n, hidden];
 * `row` is scratch space for n floats. Each head uses its own slice of every row.
 */
export function attention(q: usize, k: usize, v: usize, ctx: usize, row: usize, n: i32, hidden: i32, heads: i32): void {
  const headDim = hidden / heads;
  const headBytes = <usize>headDim << 2;
  const rowBytes = <usize>hidden << 2;
  const scale: f32 = 1.0 / Mathf.sqrt(<f32>headDim);
  memory.fill(ctx, 0, <usize>n * rowBytes);
  for (let h = 0; h < heads; h++) {
    const ho = <usize>h * headBytes;
    for (let i = 0; i < n; i++) {
      const qi = q + <usize>i * rowBytes + ho;
      let mx: f32 = -Infinity;
      for (let j = 0; j < n; j++) {
        const s = dot(qi, k + <usize>j * rowBytes + ho, headBytes) * scale;
        store<f32>(row + (<usize>j << 2), s);
        if (s > mx) mx = s;
      }
      let z: f32 = 0;
      for (let j = 0; j < n; j++) {
        const e = Mathf.exp(load<f32>(row + (<usize>j << 2)) - mx);
        store<f32>(row + (<usize>j << 2), e);
        z += e;
      }
      const inv: f32 = 1.0 / z;
      const ci = ctx + <usize>i * rowBytes + ho;
      for (let j = 0; j < n; j++) {
        const a = f32x4.splat(load<f32>(row + (<usize>j << 2)) * inv);
        const vj = v + <usize>j * rowBytes + ho;
        for (let d: usize = 0; d < headBytes; d += 16) {
          v128.store(ci + d, f32x4.add(v128.load(ci + d), f32x4.mul(a, v128.load(vj + d))));
        }
      }
    }
  }
}

/** x += y over `count` floats. */
export function addInPlace(x: usize, y: usize, count: i32): void {
  const bytes = <usize>count << 2;
  for (let k: usize = 0; k < bytes; k += 16) {
    v128.store(x + k, f32x4.add(v128.load(x + k), v128.load(y + k)));
  }
}

/** Layer normalisation of each of n rows of `hidden` floats, in place. */
export function layerNorm(x: usize, n: i32, hidden: i32, gain: usize, bias: usize, eps: f32): void {
  const rowBytes = <usize>hidden << 2;
  const invH: f32 = 1.0 / <f32>hidden;
  for (let i = 0; i < n; i++) {
    const r = x + <usize>i * rowBytes;
    let sum = f32x4.splat(0);
    for (let k: usize = 0; k < rowBytes; k += 16) sum = f32x4.add(sum, v128.load(r + k));
    const mean: f32 = (f32x4.extract_lane(sum, 0) + f32x4.extract_lane(sum, 1) + f32x4.extract_lane(sum, 2) + f32x4.extract_lane(sum, 3)) * invH;
    const m = f32x4.splat(mean);
    let sq = f32x4.splat(0);
    for (let k: usize = 0; k < rowBytes; k += 16) {
      const d = f32x4.sub(v128.load(r + k), m);
      sq = f32x4.add(sq, f32x4.mul(d, d));
    }
    const variance: f32 = (f32x4.extract_lane(sq, 0) + f32x4.extract_lane(sq, 1) + f32x4.extract_lane(sq, 2) + f32x4.extract_lane(sq, 3)) * invH;
    const inv = f32x4.splat(1.0 / Mathf.sqrt(variance + eps));
    for (let k: usize = 0; k < rowBytes; k += 16) {
      const d = f32x4.mul(f32x4.sub(v128.load(r + k), m), inv);
      v128.store(r + k, f32x4.add(f32x4.mul(d, v128.load(gain + k)), v128.load(bias + k)));
    }
  }
}

/** erf(x), Abramowitz and Stegun 7.1.26; the error is below 1.5e-7. */
// @ts-ignore: decorator
@inline
function erf(x: f32): f32 {
  const ax: f32 = Mathf.abs(x);
  const t: f32 = 1.0 / (1.0 + 0.3275911 * ax);
  const poly: f32 = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  const y: f32 = 1.0 - poly * Mathf.exp(-ax * ax);
  return x < 0 ? -y : y;
}

/** GELU, the exact form BERT uses, over `count` floats in place. */
export function gelu(x: usize, count: i32): void {
  const bytes = <usize>count << 2;
  for (let k: usize = 0; k < bytes; k += 4) {
    const val = load<f32>(x + k);
    store<f32>(x + k, 0.5 * val * (1.0 + erf(val * 0.70710678)));
  }
}

/** tanh over `count` floats in place. */
export function tanhInPlace(x: usize, count: i32): void {
  const bytes = <usize>count << 2;
  for (let k: usize = 0; k < bytes; k += 4) store<f32>(x + k, Mathf.tanh(load<f32>(x + k)));
}
