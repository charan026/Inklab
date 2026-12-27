import { $, browserMode, api, download, icon, models, pct, tag } from './ui.js'
import { raster, showSample } from './board.js'

const label = (k) => (k === 'ensemble' ? '<b>Ensemble</b>' : tag(k))
const link = '<a class="outline" href="#playground">Playground ' + '<span>↗</span></a>'

function rotation(report) {
  const line = (a) => `<div><b>${pct(report.rotation[a].ensemble)}</b>
    <div class="column"><div style="height:${pct(report.rotation[a].ensemble)};opacity:${a ? 0.65 : 1}"></div></div>
    <span>${a}°</span></div>`
  return `<h2>${icon('rotate-ccw')}Rotation robustness</h2>
    <p>Ensemble accuracy on all 10,000 test images at each angle, using the original labels.</p>
    <div class="columns">${report.angles.map(line).join('')}</div>
    <p>Large rotations can change a digit’s meaning. These scores measure sensitivity to that shift.</p>`
}

export function benchmarks(report) {
  const r = report.route
  const rows = ['ensemble', ...Object.keys(models)]
    .map((k) => {
      const m = report.models[k]
      return `<tr><td>${label(k)}</td><td>${m.parameters?.toLocaleString('en-US') || 'All three'}</td>
      <td><b>${pct(m.accuracy, 2)}</b></td><td>${m.nll.toFixed(4)}</td>
      <td>${m.raw_ece ? pct(m.raw_ece, 3) : '—'}</td><td>${pct(m.ece, 3)}</td></tr>`
    })
    .join('')
  $('#benchmarks').innerHTML = `
    <div class="intro"><div><h1>Benchmarks</h1><p>MNIST · 55,000 training images · 5,000 calibration images · 10,000 test images</p></div>
      <button class="primary" id="report-download">${icon('download')}Export report</button></div>
    <article>
      <h2>${icon('chart-column')}Held-out performance</h2>
      <div class="scroll"><table><thead><tr><th>Model</th><th>Parameters</th><th>Accuracy</th><th>Log loss</th><th>Raw ECE</th><th>Final ECE</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p>Lower log loss and expected calibration error (ECE) are better. ECE uses 10 equal-width bins. Each model has a temperature fitted on the calibration set. The ensemble averages their probabilities.</p>
    </article>
    <article>
      <div class="card-head"><h2>${icon('scan-search')}Failure explorer</h2>
        <select id="cases" aria-label="Choose error group"><option value="missed">Passed review rule</option><option value="mistakes">All errors</option><option value="review">Flagged examples</option></select></div>
      <p>The review rule flagged ${r.reviewed} inputs, catching ${r.caught_errors} of ${r.total_errors} errors. The other ${r.total_errors - r.caught_errors} errors had unanimous votes and ≥90% confidence. Select a digit to inspect its prediction.</p>
      <div class="row"><div id="cases-list"></div><button id="next" class="outline">More ${icon('arrow-right')}</button></div>
    </article>
    <article>
      <div class="card-head"><h2>${icon('settings-2')}Review threshold simulator</h2><button class="outline" id="reset-policy">Reset to 90%</button></div>
      <p>Replay the test set with a different confidence cutoff. Unanimity is always required. This simulation leaves the live policy unchanged.</p>
      <label class="policy" for="threshold">Minimum confidence
        <input type="range" min="50" max="100" step="1" value="90" id="threshold"><output for="threshold"></output>
      </label>
      <div class="scroll"><table><thead><tr><th>Test inputs</th><th>Accepted</th><th>Sent to review</th><th>Errors accepted</th><th>Accepted accuracy</th></tr></thead>
        <tbody id="simulator"></tbody></table></div>
    </article>
    <div class="double">
      <article>${rotation(report)}</article>
      <article>
        <div class="card-head"><h2>${icon('grid-2x2')}Confusion matrix</h2><select aria-label="Choose model" id="matrix-model">
          <option value="ensemble">Ensemble</option>${Object.entries(models)
            .map(([k, v]) => `<option value="${k}">${v[0]}</option>`)
            .join('')}</select></div>
        <p>Rows show true labels. Columns show predicted labels.</p>
        <div id="matrix"></div>
      </article>
    </div>`
  const slider = $('#threshold')
  function replay() {
    $('output').textContent = slider.value + '%'
    $('#simulator').innerHTML = [0, 30]
      .map((angle) => {
        const { accepted, errors } = report.sweep[angle][slider.value]
        return `<tr><td>${angle === 0 ? 'Upright' : 'Rotated +30°'}</td><td>${accepted}</td>
        <td>${report.test - accepted}</td><td>${errors}</td><td>${accepted ? pct(1 - errors / accepted, 2) : '—'}</td></tr>`
      })
      .join('')
  }
  slider.oninput = replay
  $('#reset-policy').onclick = () => {
    slider.value = 90
    replay()
  }
  replay()
  $('#report-download').onclick = () => download('inklab-benchmarks', report)
  const choose = $('#matrix-model')
  function matrix() {
    const m = report.models[choose.value].confusion
    $('#matrix').innerHTML =
      '<span></span>' +
      m.map((_, i) => '<b>' + i + '</b>').join('') +
      m
        .map(
          (row, i) =>
            '<b>' +
            i +
            '</b>' +
            row
              .map((n, j) => {
                const opacity = n ? 0.1 + Math.log(n + 1) / 8 : 0
                return `<span title="True ${i} → predicted ${j}: ${n}" style="background:rgba(66,85,239,${opacity});color:${n > 40 ? 'white' : n ? '#2236bd' : '#959aae'}">${n}</span>`
              })
              .join(''),
        )
        .join('')
  }
  choose.onchange = matrix
  matrix()
  let offset = 0,
    generation = 0
  async function cases() {
    const gen = ++generation
    const ids = report.samples[$('#cases').value]
    $('#next').hidden = ids.length <= 6
    const list = $('#cases-list')
    list.textContent = 'Loading…'
    try {
      const samples = await Promise.all(ids.slice(offset, offset + 6).map((id) => api('samples/' + id)))
      if (gen !== generation) return
      list.replaceChildren(
        ...samples.map((sample) => {
          const b = document.createElement('button')
          b.append(raster(sample.pixels), 'Label ' + sample.label)
          b.title = 'Inspect MNIST test image #' + sample.id
          b.onclick = () => {
            showSample(sample)
            location.hash = 'playground'
          }
          return b
        }),
      )
      if (!samples.length) list.textContent = 'No examples in this group.'
    } catch (e) {
      list.textContent = e.message
    }
  }
  $('#cases').onchange = () => {
    offset = 0
    cases()
  }
  $('#next').onclick = () => {
    offset += 6
    if (offset >= report.samples[$('#cases').value].length) offset = 0
    cases()
  }
  cases()
}

const steps = {
  normalize: [
    'Input preparation',
    'focus',
    'Center a sketch by ink mass after fitting it into a 20 × 20 box. Native MNIST pixels pass through unchanged.',
  ],
  classify: [
    'Neural networks',
    'network',
    'Compute CNN, MLP and ViT logits. Scale each by its validation temperature and apply softmax.',
  ],
  consensus: [
    'Consensus gate',
    'git-branch',
    'Average class probabilities. Route disagreements or scores below 90% to review.',
  ],
  review_case: [
    'Review',
    'triangle-alert',
    'Rank the two leading candidates and identify the models voting for each.',
  ],
  retrieve: [
    'Neighbor search',
    'scan-search',
    'Compare CNN features against 2,000 training vectors using cosine similarity.',
  ],
  occlude: [
    'Occlusion maps',
    'layers-3',
    'Mask 196 overlapping patches to measure how much each model’s top logit drops.',
  ],
  rotate_test: [
    'Rotation test',
    'rotate-ccw',
    'Evaluate seven orientations and compare class probabilities.',
  ],
}

export function pipeline(run, report) {
  const page = $('#pipeline')
  page.innerHTML = `<div class="intro"><div><h1>Inference pipeline</h1><p>${browserMode ? 'Browser' : 'LangGraph'} execution trace for the current drawing.</p></div>${link}</div>`
  if (!run) {
    page.innerHTML += '<article>Draw a digit or load a sample to inspect a run.</article>'
    return
  }
  const total = run.trace.reduce((s, node) => s + node.ms, 0)
  page.innerHTML += `<div class="trace-layout"><article><div class="card-head"><h2>${icon('workflow')}Execution trace</h2><b>${total.toFixed(2)} ms</b></div>
    <p>Sum of recorded node times, excluding network and graph overhead.</p>
    <div class="trace">${run.trace
      .map(({ node, ms }) => {
        const [title, glyph, desc] = steps[node]
        return `<div class="step"><span class="emblem">${icon(glyph)}</span><div><h3>${title}</h3><p>${desc}</p></div><code>${ms.toFixed(2)} ms</code></div>`
      })
      .join('')}</div></article>
    <aside><article><h2>Model input</h2><div id="normalized"></div>
      <h3>Digit ${run.ensemble.digit} · ${pct(run.ensemble.confidence)}</h3>
      <p>${run.ensemble.agree} of 3 models agree. ${run.review ? 'Routed to review.' : 'Review skipped.'}</p>
      ${(run.alternatives || []).map((a) => `<p>Digit ${a.digit} · ${a.supporters.map((k) => models[k][0]).join(', ') || 'No votes'}</p>`).join('')}
      <p>Weights · ${report.sha256.slice(0, 12)}</p></article>
      <article><h2>${icon('sparkles')}Ask InkLab</h2>
        <p>${browserMode ? 'This public demo uses keyword matching to select evidence from the current run. The Python edition includes LangChain retrieval and optional Ollama generation.' : 'When you ask a question, a LangChain retriever ranks evidence from the run and benchmark report. An optional Ollama model can summarize it.'}</p>
        <button class="outline" id="open-chat">Ask about this run</button></article></aside></div>`
  $('#normalized').append(raster(run.input))
  $('#open-chat').onclick = () => $('.ask').click()
}
