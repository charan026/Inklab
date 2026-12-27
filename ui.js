export const $ = (selector) => document.querySelector(selector)
export const $$ = (selector) => [...document.querySelectorAll(selector)]
export const icon = (name) => `<svg aria-hidden="true"><use href="./icons.svg#${name}"></use></svg>`
export const pct = (n, digits = 1) => (100 * n).toFixed(digits) + '%'
export const models = {
  cnn: ['CNN', 'Convolutional network', '#455bfa', 'layers-3'],
  mlp: ['MLP', 'Multilayer perceptron', '#9151ed', 'network'],
  vit: ['ViT', 'Vision transformer', '#0db49d', 'grid-2x2'],
}
export const tag = (k) => `<span class="tag" style="--color:${models[k][2]}">${models[k][0]}</span>`

export const browserMode = document.documentElement.hasAttribute('data-browser')
export async function api(path, body) {
  if (browserMode) {
    const { browserApi } = await import('./browser.js')
    return browserApi(path, body)
  }
  const response = await fetch(
    '/api/' + path,
    body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : {},
  )
  if (!response.ok) throw new Error('Request failed (' + response.status + '). Please try again.')
  return response.json()
}

export function download(name, data) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
  )
  link.download = name + '.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
