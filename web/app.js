import { initBoard, raster, showSample } from './board.js'
import { benchmarks, pipeline } from './reports.js'

import { $, $$, browserMode, api, pct, models, tag, icon, download } from './ui.js'

let pixels, analysis, report, source
let tab = 'maps'
let version = 0
let samplesVersion = 0

function showError(e) {
  $('#error').hidden = false
  $('#error').textContent = e.message
}

async function samples(digits) {
  const id = ++samplesVersion
  const rows = await Promise.all(
    digits.map((d) => {
      const ids = report.samples[d]
      return api('samples/' + ids[Math.floor(Math.random() * ids.length)])
    }),
  )
  if (id !== samplesVersion) return
  $('#samples').replaceChildren(
    ...rows.map((row) => {
      const button = document.createElement('button')
      button.setAttribute('aria-label', 'Load sample ' + row.label)
      button.dataset.id = row.id
      button.append(raster(row.pixels, '#181b27'))
      button.onclick = () => showSample(row)
      return button
    }),
  )
}

function display() {
  const result = analysis?.ensemble
  const winner = result?.digit
  $('#winner').textContent = winner ?? '–'
  $('#score').innerHTML = result ? (result.confidence * 100).toFixed(1) + '<small>%</small>' : '—'
  const status = $('#agreement')
  status.className = 'badge'
  if (result) {
    const warn = analysis.review
    status.classList.add(warn ? 'warn' : 'ok')
    status.innerHTML = warn
      ? icon('triangle-alert') + 'Review suggested'
      : icon('check-check') + 'All models agree'
  } else
    status.textContent = pixels ? (browserMode ? 'Running models…' : 'Analyzing…') : 'Waiting for input'
  $('#distribution').innerHTML = Array.from({ length: 10 }, (_, i) => {
    const value = result?.probabilities[i] ?? 0
    return `<div class="bin ${i === winner ? 'top-bin' : ''}" title="Digit ${i} · ${pct(value, 3)}">
      <div style="height:${value * 72}px"></div>${i}</div>`
  }).join('')
  $('#model-list').innerHTML = Object.entries(models)
    .map(([key, [name, desc, color, glyph]]) => {
      const vote = analysis?.models[key]
      return `<div class="model-row" style="--color:${color}">
      <div class="model-name"><div class="emblem">${icon(glyph)}</div><div><b>${name}</b><small>${desc}</small></div></div>
      <div class="vote">${vote?.digit ?? '–'}</div>
      <div class="meter"><div class="track"><div style="width:${pct(vote?.confidence ?? 0)}"></div></div>
      <span>${vote ? pct(vote.confidence) : '—'}</span></div></div>`
    })
    .join('')
  const mismatch = result && source && source.label !== winner
  $('#review').hidden = !analysis?.review && !mismatch
  $('#review').textContent =
    (mismatch ? 'Test label ' + source.label + ' · Incorrect prediction. ' : '') +
    (analysis?.review
      ? 'Top candidates — ' +
        analysis.alternatives.map((a) => a.digit + ' (' + pct(a.probability) + ')').join(' and ')
      : '')
  $('.ask').disabled = $('#export').disabled = !analysis
  insights()
  pipeline(analysis, report)
}

async function analyze(input, sample) {
  const current = ++version
  pixels = input
  source = sample
  analysis = null
  $('#messages').replaceChildren()
  $('#error').hidden = true
  $$('#samples button').forEach((b) =>
    b.classList.toggle('selected', Number(b.dataset.id) === sample?.id),
  )
  if (!input) return display()
  $('.ask').disabled = $('#export').disabled = true
  const delay = setTimeout(() => current === version && display(), 200)
  try {
    const response = await api('analyze', { pixels })
    if (current !== version) return
    analysis = response
    display()
  } catch (e) {
    if (current === version) {
      pixels = null
      display()
      showError(e)
    }
  } finally {
    clearTimeout(delay)
  }
}

function heatmap(values) {
  const colors = [
    [21, 24, 37],
    [41, 39, 113],
    [69, 56, 215],
    [37, 137, 255],
    [36, 223, 219],
    [255, 222, 81],
    [255, 97, 65],
  ]
  const c = document.createElement('canvas')
  c.width = c.height = 224
  const g = c.getContext('2d')
  const data = g.createImageData(224, 224)
  // Bilinear interpolation of samples taken every other input pixel.
  const at = (x, y) => values[Math.min(13, y) * 14 + Math.min(13, x)]
  for (let j = 0; j < 224; j++)
    for (let i = 0; i < 224; i++) {
      const u = Math.max(0, (i - 4) / 16),
        v = Math.max(0, (j - 4) / 16)
      const x = Math.floor(u),
        y = Math.floor(v),
        dx = u - x,
        dy = v - y
      const val =
        ((1 - dx) * at(x, y) + dx * at(x + 1, y)) * (1 - dy) +
        ((1 - dx) * at(x, y + 1) + dx * at(x + 1, y + 1)) * dy
      const t = 6 * val ** 0.8
      const idx = Math.min(5, Math.floor(t))
      const offset = (j * 224 + i) * 4
      for (let ch = 0; ch < 3; ch++)
        data.data[offset + ch] = colors[idx][ch] * (1 - t + idx) + colors[idx + 1][ch] * (t - idx)
      data.data[offset + 3] = 255
    }
  g.putImageData(data, 0, 0)
  g.globalAlpha = 0.3
  g.drawImage(raster(analysis.input), 0, 0, 224, 224)
  return c
}

function insights() {
  const el = $('#insight')
  if (!analysis) {
    el.innerHTML =
      '<p>' +
      (pixels ? 'Analyzing strokes…' : 'Draw a digit or choose a sample to see model insights.') +
      '</p>'
    return
  }
  if (tab === 'maps') {
    el.innerHTML = `<div class="subhead"><p>Warmer colors show where hiding part of the digit most reduces each model’s score.</p>
      <div class="legend">Low<i></i>High</div></div><div class="maps"></div>`
    for (const key in models) {
      const card = document.createElement('div')
      card.className = 'heat'
      card.innerHTML = tag(key)
      card.append(heatmap(analysis.maps[key]))
      $('.maps').append(card)
    }
    return
  }
  const similar = tab === 'neighbors'
  const entries = analysis[tab]
  el.innerHTML = `<div class="subhead"><p>${
    similar
      ? 'Nearest training digits by cosine similarity in the CNN’s feature space, from a gallery of 2,000.'
      : 'Ensemble predictions after rotating the input. Orange outlines mark a change in prediction.'
  }</p></div>
    <div class="thumbs" style="--n:${entries.length}"></div>`
  entries.forEach((row) => {
    const card = document.createElement('div')
    card.className = 'thumb'
    const c = raster(row.pixels || analysis.input)
    if (!similar) {
      const g = c.getContext('2d')
      g.clearRect(0, 0, 28, 28)
      g.translate(14, 14)
      g.rotate((-row.angle * Math.PI) / 180)
      g.drawImage(raster(analysis.input), -14, -14)
      card.classList.toggle('changed', row.digit !== analysis.ensemble.digit)
    }
    card.innerHTML = similar
      ? `Label ${row.label}<small>Cosine ${row.similarity.toFixed(3)}</small>`
      : `${row.angle}° → ${row.digit}<small>${pct(row.confidence)}</small>`
    card.prepend(c)
    $('.thumbs').append(card)
  })
}

function route() {
  const active = ['benchmarks', 'pipeline'].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : 'playground'
  $$('main section').forEach((s) => (s.hidden = s.id !== active))
  $$('nav a').forEach((a) => a.classList.toggle('active', a.hash === '#' + active))
  window.scrollTo(0, 0)
}

function assistant() {
  const dialog = $('#chat')
  const messages = $('#messages')
  const input = $('form input')
  $('.ask').onclick = () => {
    $('#context').textContent =
      'Current prediction · ' + analysis.ensemble.digit + ' at ' + pct(analysis.ensemble.confidence)
    dialog.showModal()
    input.focus()
  }
  function bubble(text, cls) {
    const p = document.createElement('p')
    p.className = cls
    p.textContent = text
    messages.append(p)
    messages.scrollTop = messages.scrollHeight
    return p
  }
  for (const text of [
    'Why this prediction?',
    'Which strokes matter?',
    'How stable is it?',
    'Do all models agree?',
  ]) {
    const button = document.createElement('button')
    button.textContent = text
    button.onclick = () => {
      input.value = text
      $('form').requestSubmit()
    }
    $('#prompts').append(button)
  }
  $('form').onsubmit = async (e) => {
    e.preventDefault()
    const question = input.value.trim()
    if (!question || input.disabled) return
    bubble(question, 'user')
    input.value = ''
    input.disabled = true
    const reply = bubble('Checking the evidence…', 'reply')
    try {
      const answer = await api('ask', { pixels, question })
      reply.textContent = answer.text
      const source = document.createElement('small')
      source.textContent = [answer.mode, ...answer.sources].join(' · ')
      reply.append(source)
    } catch (e) {
      reply.textContent = e.message
    }
    input.disabled = false
    messages.scrollTop = messages.scrollHeight
    input.focus()
  }
}

async function init() {
  if (browserMode) {
    $('footer span').textContent = 'MNIST · ONNX Runtime Web'
    $('footer a').href = 'https://github.com/charan026/Ml_2026'
    $('footer a').innerHTML = 'GitHub ' + icon('arrow-up-right')
    $('#help p').textContent =
      'Your drawing stays in this browser. The three trained models run locally using WebAssembly.'
  }
  $$('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)))
  window.onhashchange = route
  route()
  $('#guide').onclick = () => $('#help').showModal()
  $$('.close').forEach((b) => (b.onclick = () => b.closest('dialog').close()))
  $$('dialog').forEach(
    (d) =>
      (d.onclick = (e) => {
        if (e.target === d && !d.matches(':hover')) d.close()
      }),
  )
  $$('[data-tab]').forEach(
    (button) =>
      (button.onclick = () => {
        tab = button.dataset.tab
        $$('[data-tab]').forEach((b) => b.setAttribute('aria-pressed', b === button))
        insights()
      }),
  )
  $('.ask').disabled = $('#export').disabled = true
  report = await api('report')
  $('#status').className = 'ready'
  $('#status').textContent = browserMode ? 'Browser inference' : 'System online'
  initBoard(analyze)
  assistant()
  benchmarks(report)
  $('#shuffle').onclick = () => {
    const choices = Array.from({ length: 10 }, (_, i) => i)
    const selected = Array.from(
      { length: 5 },
      () => choices.splice(Math.floor(Math.random() * choices.length), 1)[0],
    )
    samples(selected).catch(showError)
  }
  $('#export').onclick = () =>
    download('inklab-run', {
      model_sha256: report.sha256,
      sample_id: source?.id,
      label: source?.label,
      pixels,
      ...analysis,
    })
  await samples([2, 3, 5, 8, 9])
}

init().catch((e) => {
  $('#status').className = ''
  $('#status').textContent = 'Unavailable'
  showError(e)
})
