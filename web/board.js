// Retain a high-resolution transparent ink layer. Only the grayscale raster is sent.
const canvas = document.querySelector('#drawing')
const ctx = canvas.getContext('2d', { willReadFrequently: true })
canvas.width = 900
canvas.height = 600
const history = []
let active = null
let erase = false
let original = null
let replace = false
let notify

export function raster(pixels, color = '#fff', size = 28) {
  const c = document.createElement('canvas')
  c.width = c.height = size
  const g = c.getContext('2d')
  g.fillStyle = color
  g.fillRect(0, 0, size, size)
  const data = g.getImageData(0, 0, size, size)
  pixels.forEach((v, i) => (data.data[i * 4 + 3] = v))
  g.putImageData(data, 0, 0)
  return c
}

function sketch() {
  const c = document.createElement('canvas')
  c.width = c.height = 112
  const g = c.getContext('2d')
  g.imageSmoothingQuality = 'high'
  g.drawImage(canvas, 0, 0, 112, (112 * 2) / 3)
  const data = g.getImageData(0, 0, 112, 112).data
  return Array.from({ length: 112 ** 2 }, (_, i) => data[4 * i + 3])
}

function update() {
  const pixels = original?.pixels || sketch()
  const blank = !pixels.some((v) => v >= 30)
  document.querySelector('#blank').hidden = !blank
  document.querySelector('#clear').disabled = blank
  document.querySelector('#undo').disabled = !history.length
  notify(blank ? null : pixels, original)
}

function save() {
  history.push({ image: ctx.getImageData(0, 0, 900, 600), original, replace })
  if (history.length > 15) history.shift()
}

function reset() {
  ctx.clearRect(0, 0, 900, 600)
  replace = false
  original = null
}

function selectEraser(value) {
  erase = value
  document.querySelector('#pen').setAttribute('aria-pressed', !erase)
  document.querySelector('#eraser').setAttribute('aria-pressed', erase)
  canvas.style.cursor = erase ? 'cell' : 'crosshair'
}

export function showSample(sample) {
  save()
  reset()
  original = sample
  replace = true
  selectEraser(false)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(raster(sample.pixels), 170, 20, 560, 560)
  update()
}

function undo() {
  const last = history.pop()
  if (!last) return
  ctx.putImageData(last.image, 0, 0)
  original = last.original
  replace = last.replace
  update()
}

function stroke(event) {
  const box = canvas.getBoundingClientRect()
  const point = {
    x: ((event.clientX - box.left) * 900) / box.width,
    y: ((event.clientY - box.top) * 600) / box.height,
  }
  ctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
  ctx.lineWidth = erase ? 70 : 42
  ctx.beginPath()
  ctx.moveTo(active.x ?? point.x, active.y ?? point.y)
  ctx.lineTo(point.x + 0.01, point.y)
  ctx.stroke()
  ctx.globalCompositeOperation = 'source-over'
  Object.assign(active, point)
}

export function initBoard(onChange) {
  notify = onChange
  ctx.strokeStyle = '#fff'
  ctx.lineJoin = ctx.lineCap = 'round'
  ctx.lineWidth = 39
  ctx.stroke(
    new Path2D(
      'M 302 133 C 374 121 465 132 553 122 Q 613 114 593 147 C 531 238 440 372 405 475 M 361 367 Q 422 356 569 336',
    ),
  )
  replace = true
  update()
  document.querySelector('#clear').onclick = () => {
    save()
    reset()
    selectEraser(false)
    update()
  }
  document.querySelector('#undo').onclick = undo
  document.querySelector('#pen').onclick = () => selectEraser(false)
  document.querySelector('#eraser').onclick = () => selectEraser(true)
  window.addEventListener('keydown', (e) => {
    if (
      e.key === 'z' &&
      (e.ctrlKey || e.metaKey) &&
      !document.querySelector('dialog[open]') &&
      !document.querySelector('#playground').hidden
    ) {
      e.preventDefault()
      undo()
    }
  })
  canvas.onpointerdown = (event) => {
    if (event.button !== 0 || active) return
    save()
    if (replace && !erase) reset()
    original = null
    replace = false
    document.querySelector('#blank').hidden = true
    canvas.setPointerCapture(event.pointerId)
    active = { id: event.pointerId }
    stroke(event)
  }
  canvas.onpointermove = (event) => {
    if (active?.id === event.pointerId) stroke(event)
  }
  canvas.onlostpointercapture = (event) => {
    if (event.pointerId !== active?.id) return
    active = null
    update()
  }
}
