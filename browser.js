const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
const pending = new Map()
let sequence = 0,
  last,
  report,
  samples
worker.onmessage = ({ data: { id, result, error } }) => {
  const task = pending.get(id)
  pending.delete(id)
  if (error) task.reject(new Error(error))
  else task.resolve(result)
}
worker.onerror = () => {
  for (const task of pending.values())
    task.reject(
      new Error('The model worker could not start. Reload in a browser with WebAssembly support.'),
    )
  pending.clear()
}

async function read(name) {
  const response = await fetch('./' + name + '.json')
  if (!response.ok) throw new Error('Failed to load ' + name)
  return response.json()
}

function predict(pixels) {
  if (last?.pixels === pixels) return last.promise
  const id = ++sequence
  const promise = new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject })
    worker.postMessage({ id, pixels })
  })
  last = { pixels, promise }
  return promise
}

function explain(question, run, metrics) {
  const pct = (v) => (v * 100).toFixed(2) + '%'
  const e = run.ensemble
  const labels = { cnn: 'CNN', mlp: 'MLP', vit: 'ViT' }
  const votes = Object.entries(run.models)
    .map(([k, m]) => labels[k] + ' → ' + m.digit + ' (' + pct(m.confidence) + ')')
    .join(', ')
  const changes = run.stress.filter((s) => s.digit !== e.digit).map((s) => s.angle + '° → ' + s.digit)
  const areas = Object.entries(run.maps).map(([k, map]) => {
    const i = map.indexOf(Math.max(...map))
    return labels[k] + ' (' + (i % 14) * 2 + ', ' + Math.floor(i / 14) * 2 + ')'
  })
  const reply = (source, text) => ({ mode: 'Browser evidence', sources: [source], text })
  if (/rotat|tilt|angle|stable|robust|turn|flip/i.test(question))
    return reply(
      'Rotation test',
      'The ensemble kept its original prediction at ' +
        (7 - changes.length) +
        ' of 7 angles. ' +
        (changes.length ? 'Changes included ' + changes.join(', ') + '.' : ''),
    )
  if (/stroke|heat|pixel|occlu|focus|attention|region/i.test(question))
    return reply(
      'Occlusion',
      'Hiding a 5×5 patch had the largest effect near these coordinates from the top left of the 28×28 input. ' +
        areas.join(', ') +
        '.',
    )
  if (/neighbor|neighbour|similar|nearest|gallery/i.test(question))
    return reply(
      'Similar digits',
      'Nearest training labels by CNN cosine similarity were ' +
        run.neighbors.map((n) => n.label).join(', ') +
        '. These examples do not vote.',
    )
  if (/accurac|training|benchmark|mistake|error|mnist/i.test(question))
    return reply(
      'Benchmarks',
      'The ensemble scored ' +
        pct(metrics.models.ensemble.accuracy) +
        ' on 10,000 MNIST test digits. The review rule caught ' +
        metrics.route.caught_errors +
        ' of ' +
        metrics.route.total_errors +
        ' errors.',
    )
  if (/agree|vote|uncertain|review|threshold|model|cnn|vit|mlp/i.test(question))
    return reply(
      'Consensus',
      votes +
        '. ' +
        (run.review ? 'Review suggested.' : 'All models agree.') +
        ' Automatic acceptance requires unanimity and at least 90% confidence.',
    )
  if (/why|predict|confiden|class|digit|number|result|explain|score/i.test(question))
    return reply(
      'Prediction',
      'The ensemble selected ' +
        e.digit +
        ' with ' +
        pct(e.confidence) +
        ' confidence by averaging all three calibrated probability vectors. ' +
        votes +
        '.',
    )
  return {
    mode: 'Browser evidence',
    sources: [],
    text: 'Try asking about the prediction, votes, strokes, rotations, similar digits or accuracy.',
  }
}

export async function browserApi(path, body) {
  report ??= read('report')
  if (path === 'report') return report
  if (path.startsWith('samples/')) {
    samples ??= read('samples')
    return (await samples)[path.split('/')[1]]
  }
  const result = await predict(body.pixels)
  return path === 'ask' ? explain(body.question, result, await report) : result
}
