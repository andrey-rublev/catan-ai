// Stands in for the app's server on the demo page: it replays one recorded game. See scripts/build_demo.py.
;(() => {
  const home = 'https://github.com/andrey-rublev/catan-ai#get-it'
  const base = document.currentScript.src.replace(/[^/]*$/, '')
  const game = fetch(base + 'game.json').then((answer) => answer.json())
  const id = 'DEMO'
  localStorage.setItem('game:' + id, JSON.stringify({ id, tokens: { watch: null }, invites: {} }))
  if (location.hash !== '#' + id) history.replaceState(null, '', '#' + id)

  // Leaving the game would open a lobby that has no server behind it.
  const replaceState = history.replaceState.bind(history)
  history.replaceState = (state, title, url) => {
    if (url !== undefined && !String(url).includes('#')) location.href = home
    else replaceState(state, title, url)
  }

  const realFetch = window.fetch.bind(window)
  window.fetch = (input, init) => {
    if (init?.method === 'POST' && String(input).endsWith('/api/games')) {
      location.reload() // "Play again" plays this game again.
      return new Promise(() => {})
    }
    return String(input.url ?? input).includes('/api/')
      ? Promise.resolve(new Response('{}', { status: 404, headers: { 'Content-Type': 'application/json' } }))
      : realFetch(input, init)
  }
  if ('serviceWorker' in navigator)
    Object.defineProperty(navigator, 'serviceWorker', { value: { register: () => Promise.resolve() } })

  window.WebSocket = class {
    static OPEN = 1
    readyState = 0
    step = 0
    paused = false
    delay = 550
    constructor(url) {
      if (!url.endsWith('/api/games/' + id)) return void setTimeout(() => this.onclose?.({ code: 4403 }))
      game.then((steps) => {
        if (this.readyState === 3) return
        this.steps = steps
        this.frame = steps[0]
        this.readyState = 1
        this.onopen?.()
      })
    }
    send(text) {
      const said = JSON.parse(text)
      if (said.delay_ms !== undefined) this.delay = said.delay_ms
      if (said.control === 'step') this.next()
      else {
        if (said.control) this.paused = said.control === 'pause'
        this.say()
      }
      this.plan()
    }
    say() {
      const frame = { ...this.frame, paused: this.paused, delay_ms: this.delay }
      setTimeout(() => this.readyState === 1 && this.onmessage?.({ data: JSON.stringify(frame) }))
    }
    next() {
      if (this.step + 1 >= this.steps.length) return
      this.frame = { ...this.frame, ...this.steps[++this.step] }
      this.say()
    }
    // The page shows a move for as long as it needs. Waiting for it keeps the two together.
    plan() {
      clearTimeout(this.timer)
      if (this.paused || this.readyState !== 1 || this.step + 1 >= this.steps.length) return
      this.timer = setTimeout(() => {
        const shown = Number(document.querySelector('main.game')?.dataset.rev ?? -1)
        if (!document.hidden && shown >= this.frame.rev) this.next()
        this.plan()
      }, Math.max(60, this.delay))
    }
    close() {
      this.readyState = 3
      clearTimeout(this.timer)
    }
  }

  addEventListener('DOMContentLoaded', () => {
    const bar = document.createElement('aside')
    bar.className = 'demo-bar'
    bar.innerHTML = `<style>
        .demo-bar { display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: center; justify-content: center;
          padding: 8px 16px; background: #0b2a3b; color: #f7ecd6; font: 600 15px/1.4 'Nunito Sans Variable', system-ui, sans-serif; }
        .demo-bar a { color: #ffd27a; text-underline-offset: 3px; }
        .demo-bar a:focus-visible { outline: 3px solid #ffd27a; outline-offset: 3px; }
      </style>
      <span>A recorded game: Expert against three Hard AIs.</span>
      <a href="${home}">Get Catan AI for Windows and play it yourself</a>`
    document.body.prepend(bar)
  })
})()
