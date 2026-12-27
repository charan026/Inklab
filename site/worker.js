// CPU inference stays off the drawing thread. Match the Python analysis response.
import * as ort from './ort.wasm.min.mjs'
ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href
const names = ['cnn', 'mlp', 'vit']
let model, gallery, report

async function load() {
  const [session, bytes, metrics] = await Promise.all([
    ort.InferenceSession.create('./ensemble.onnx', { executionProviders: ['wasm'] }),
    fetch('./gallery.bin').then((r) => r.arrayBuffer()),
    fetch('./report.json').then((r) => r.json()),
  ])
  model = session
  report = metrics
  const count = bytes.byteLength / (96 * 4 + 1 + 784)
  gallery = {
    count,
    features: new Float32Array(bytes, 0, count * 96),
    labels: new Uint8Array(bytes, count * 96 * 4, count),
    images: new Uint8Array(bytes, count * (96 * 4 + 1)),
  }
}

// The crop uses a separable antialiased triangle filter like PyTorch bilinear resize.
function weights(length, target) {
  const scale = length / target
  const radius = Math.max(1, scale)
  return Array.from({ length: target }, (_, i) => {
    const center = (i + 0.5) * scale - 0.5
    const indices = []
    let total = 0
    for (
      let j = Math.max(0, Math.ceil(center - radius));
      j <= Math.min(length - 1, center + radius);
      j++
    ) {
      const weight = Math.max(0, 1 - Math.abs(j - center) / radius)
      total += weight
      indices.push([j, weight])
    }
    return indices.map(([j, w]) => [j, w / total])
  })
}

function prepare(pixels) {
  if (pixels.length === 784) return Float32Array.from(pixels, (p) => p / 255)
  let top = 112,
    left = 112,
    right = 0,
    bottom = 0
  pixels.forEach((v, i) => {
    if (v <= 25) return
    const y = Math.floor(i / 112),
      x = i % 112
    left = Math.min(left, x)
    right = Math.max(right, x)
    top = Math.min(top, y)
    bottom = Math.max(bottom, y)
  })
  const w = right - left + 1,
    h = bottom - top + 1
  if (w < 1 || h < 1) throw new Error('Draw a single digit.')
  const scale = 20 / Math.max(w, h)
  const width = Math.max(1, Math.round(w * scale)),
    height = Math.max(1, Math.round(h * scale))
  const xs = weights(w, width),
    ys = weights(h, height)
  const image = new Float32Array(width * height)
  let mx = 0,
    my = 0,
    sum = 0
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      let v = 0
      for (const [j, wy] of ys[y])
        for (const [i, wx] of xs[x]) v += (pixels[(j + top) * 112 + i + left] * wx * wy) / 255
      image[y * width + x] = v
      sum += v
      mx += x * v
      my += y * v
    }
  const offset = (moment, n) => Math.max(0, Math.min(28 - n, Math.round(13.5 - moment / sum)))
  const dx = offset(mx, width),
    dy = offset(my, height)
  const output = new Float32Array(784)
  for (let y = 0; y < height; y++)
    output.set(image.subarray(y * width, (y + 1) * width), (y + dy) * 28 + dx)
  return output
}

function rotation(image, degrees) {
  const t = (degrees * Math.PI) / 180,
    a = Math.cos(t),
    b = Math.sin(t)
  const at = (x, y) => (x >= 0 && x < 28 && y >= 0 && y < 28 ? image[y * 28 + x] : 0)
  return image.map((_, i) => {
    const u = (i % 28) - 13.5,
      v = Math.floor(i / 28) - 13.5
    const px = a * u - b * v + 13.5,
      py = b * u + a * v + 13.5
    const x = Math.floor(px),
      y = Math.floor(py),
      fx = px - x,
      fy = py - y
    return (
      (at(x, y) * (1 - fx) + at(x + 1, y) * fx) * (1 - fy) +
      (at(x, y + 1) * (1 - fx) + at(x + 1, y + 1) * fx) * fy
    )
  })
}

function describe(probabilities) {
  const confidence = Math.max(...probabilities)
  return { digit: probabilities.indexOf(confidence), confidence, probabilities }
}

function classify(output, index) {
  return Object.fromEntries(
    names.map((k) => {
      const logits = Array.from(output[k].data.subarray(index * 10, index * 10 + 10))
      const m = Math.max(...logits)
      const exp = logits.map((x) => Math.exp((x - m) / report.models[k].temperature))
      const sum = exp.reduce((a, b) => a + b)
      return [k, describe(exp.map((x) => x / sum))]
    }),
  )
}

function vote(models) {
  const result = describe(
    Array.from(
      { length: 10 },
      (_, i) => names.reduce((s, k) => s + models[k].probabilities[i], 0) / names.length,
    ),
  )
  result.agree = names.filter((k) => models[k].digit === result.digit).length
  return result
}

function nearest(features) {
  const norm = Math.max(1e-12, Math.hypot(...features))
  const scores = Array.from({ length: gallery.count }, (_, i) => {
    let dot = 0
    for (let j = 0; j < 96; j++) dot += features[j] * gallery.features[i * 96 + j]
    return { i, similarity: dot / norm }
  })
  return scores
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, 6)
    .map(({ i, similarity }) => ({
      label: gallery.labels[i],
      similarity,
      pixels: Array.from(gallery.images.subarray(i * 784, (i + 1) * 784)),
    }))
}

function infer(data) {
  return model.run({ images: new ort.Tensor('float32', data, [data.length / 784, 1, 28, 28]) })
}

async function occlusion(image, raw, models) {
  const maps = { cnn: [], mlp: [], vit: [] }
  // Small batches bound intermediate tensor memory on mobile.
  for (let offset = 0; offset < 196; offset += 28) {
    const batch = new Float32Array(784 * 28)
    for (let i = 0; i < 28; i++) {
      const x = ((offset + i) % 14) * 2,
        y = Math.floor((offset + i) / 14) * 2
      batch.set(image, 784 * i)
      for (let j = Math.max(y - 2, 0); j <= Math.min(y + 2, 27); j++) {
        const start = i * 784 + j * 28
        batch.fill(0, start + Math.max(x - 2, 0), start + Math.min(x + 3, 28))
      }
    }
    const out = await infer(batch)
    for (const k of names) {
      const digit = models[k].digit
      for (let j = 0; j < 28; j++)
        maps[k].push(Math.max(0, raw[k].data[digit] - out[k].data[j * 10 + digit]))
    }
  }
  for (const k of names) {
    const peak = Math.max(...maps[k], 1e-6)
    maps[k] = maps[k].map((v) => v / peak)
  }
  return maps
}

async function analyze(pixels) {
  const trace = []
  let start = performance.now()
  function record(node) {
    const now = performance.now()
    trace.push({ node, ms: now - start })
    start = now
  }
  const image = prepare(pixels)
  record('normalize')
  const raw = await infer(image)
  const models = classify(raw, 0)
  record('classify')
  const ensemble = vote(models)
  const review = ensemble.agree < 3 || ensemble.confidence < report.threshold
  record('consensus')
  let alternatives
  if (review) {
    alternatives = ensemble.probabilities
      .map((probability, digit) => ({
        digit,
        probability,
        supporters: names.filter((k) => models[k].digit === digit),
      }))
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 2)
    record('review_case')
  }
  const neighbors = nearest(raw.features.data)
  record('retrieve')
  const maps = await occlusion(image, raw, models)
  record('occlude')
  const rotated = new Float32Array(report.angles.length * 784)
  report.angles.forEach((angle, i) => rotated.set(rotation(image, angle), 784 * i))
  const output = await infer(rotated)
  const stress = report.angles.map((angle, i) => ({ angle, ...vote(classify(output, i)) }))
  record('rotate_test')
  return {
    input: Array.from(image, (x) => Math.round(x * 255)),
    models,
    ensemble,
    review,
    alternatives,
    neighbors,
    maps,
    stress,
    trace,
  }
}

let ready,
  queue = Promise.resolve()
self.onmessage = ({ data: { pixels, id } }) => {
  queue = queue
    .then(async () => {
      ready ??= load()
      await ready
      self.postMessage({ id, result: await analyze(pixels) })
    })
    .catch((error) => self.postMessage({ id, error: error.message }))
}
