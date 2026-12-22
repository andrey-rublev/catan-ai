import { useState, useEffect, useRef } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Pause,
  Play,
  Monitor,
  Square,
  CheckCircle2,
  Circle,
  RefreshCw,
  ExternalLink,
} from 'lucide-react'
import './bridge.css'

interface Setup {
  wsl: boolean
  ubuntu: boolean
  ready: boolean
  error: string
  models: string[]
}
interface Player {
  id: string
  name: string
  phase: string
  model: string
  delay: number
  screen: number
  viewer: string | null
  closed: boolean
  paused: boolean
  auto: boolean
  warning: string
  error: string
  stats?: { turn: number; vp: number; hand: number[]; dev: number[]; players: number }
  suggestion?: { label: string; token: string }
  events: { time: string; text: string }[]
}

async function request(path: string, body?: object) {
  const response = await fetch('/api/bridge' + path, {
    headers: { 'X-Tidehold': 'bridge', 'Content-Type': 'application/json' },
    method: body ? 'POST' : 'GET',
    body: JSON.stringify(body),
    cache: 'no-store',
  })
  const data = await response.json()
  if (!response.ok) throw new Error(Array.isArray(data.detail) ? data.detail[0].msg : data.detail)
  return data
}

function PlayerCard({ p, send }: { p: Player; send: (path: string) => void }) {
  const act = (cmd: string) => send('/' + p.id + '/' + cmd)
  return (
    <article className="bridge-paper bot-card">
      <div className="bridge-row">
        <h3>{p.name}</h3>
        <strong role="status">{p.paused ? 'Paused' : p.phase}</strong>
      </div>
      <p>
        {p.model} · {p.delay}s delay · {p.screen ? 'Screen ' + p.screen : 'Own window'}
      </p>
      {p.warning && <p className="bridge-notice">{p.warning}</p>}
      {p.error && <p role="alert">{p.error}</p>}
      {p.stats && (
        <div className="bot-hand">
          <b>
            Turn {p.stats.turn} · {p.stats.vp} VP
          </b>
          <div>
            {p.stats.hand.map((num, i) => (
              <span key={i}>
                {['Wood', 'Brick', 'Sheep', 'Wheat', 'Ore'][i]} <b>{num}</b>
              </span>
            ))}
          </div>
          {p.stats.dev.some(Boolean) && (
            <p>
              {p.stats.dev
                .map((num, i) =>
                  num
                    ? ['Knight', 'Road Building', 'Year of Plenty', 'Monopoly', 'VP'][i] + ' × ' + num
                    : '',
                )
                .filter(Boolean)
                .join(' · ')}
            </p>
          )}
        </div>
      )}
      {!p.closed ? (
        <>
          <div className="bot-actions">
            {p.viewer ? (
              <a href={p.viewer} target="_blank" rel="noreferrer">
                Bot’s screen <ExternalLink />
              </a>
            ) : (
              <button onClick={() => act('focus')}>
                <Monitor />
                Bot’s screen
              </button>
            )}
            <button onClick={() => act(p.paused ? 'resume' : 'pause')}>
              {p.paused ? (
                <>
                  <Play />
                  Resume
                </>
              ) : (
                <>
                  <Pause />
                  Pause
                </>
              )}
            </button>
            <button onClick={() => act(p.auto ? 'review' : 'auto')}>
              {p.auto ? 'Review moves' : 'Switch to auto'}
            </button>
            <button onClick={() => act('stop')}>
              <Square />
              Stop
            </button>
          </div>
          {p.suggestion && !p.paused && (
            <div className="bridge-notice" aria-live="polite">
              {p.auto ? 'Auto' : 'Suggested'} · {p.suggestion.label}
              {!p.auto && (
                <button className="primary" onClick={() => act('approve?token=' + p.suggestion!.token)}>
                  Approve move
                </button>
              )}
            </div>
          )}
        </>
      ) : (
        <button className="glass" onClick={() => act('dismiss')}>
          Dismiss
        </button>
      )}
      <details open>
        <summary>Event log</summary>
        <ol tabIndex={0} aria-label={'Events for ' + p.name}>
          {p.events.map((e, i) => (
            <li key={i}>
              <time>{e.time}</time>
              {e.text}
            </li>
          ))}
        </ol>
      </details>
    </article>
  )
}

export function Bridge() {
  const [players, setPlayers] = useState<Player[]>([])
  const [setup, setSetup] = useState<Setup>()
  const [checking, setChecking] = useState(false)
  const [screen, setScreen] = useState('')
  const [problem, setProblem] = useState('')
  const [offline, setOffline] = useState(false)
  const [busy, setBusy] = useState(false)
  const [terminal, setTerminal] = useState(false)
  const sequence = useRef(0)
  const roster = useRef<HTMLDivElement>(null)
  const occupied = (n: number) => players.some((p) => !p.closed && p.screen === n)
  const place = screen || String((setup?.ready && [1, 2, 3].find((n) => !occupied(n))) || 0)
  async function refresh() {
    const current = ++sequence.current
    try {
      const rows = await request('')
      if (current === sequence.current) {
        setPlayers(rows)
        setOffline(false)
      }
    } catch {
      setOffline(true)
    }
  }
  async function check() {
    setChecking(true)
    try {
      setSetup(await request('/setup'))
      setTerminal(false)
    } catch (e) {
      setProblem(String(e))
    } finally {
      setChecking(false)
    }
  }
  useEffect(() => {
    document.title = 'Player bridge · Tidehold'
    void check()
    void refresh()
    const timer = setInterval(refresh, 850)
    return () => clearInterval(timer)
  }, [])
  async function send(path: string, body: object = {}) {
    setProblem('')
    try {
      await request(path, body)
      if (path.startsWith('/setup/')) setTerminal(true)
      await refresh()
      if (path === '') {
        setScreen('')
        if (innerWidth < 800) roster.current?.scrollIntoView()
      }
    } catch (e) {
      setProblem(String(e))
    }
  }
  return (
    <>
      <header>
        <a href="/" className="brand">
          <img src="/crest.svg" alt="" />
          Tidehold
        </a>
        <a className="glass bridge-back" href="/">
          <ArrowLeft size={17} />
          Lobby
        </a>
      </header>
      <main className="bridge">
        <h1>Player bridge</h1>
        <p>Run AI players in a private Colonist room with friends.</p>
        {offline && (
          <p role="alert">Connection lost. Check the local server before sending another command.</p>
        )}
        {problem && <p className="bridge-problem" role="alert">{problem}</p>}
        <div className="bridge-grid">
          <form
            className="bridge-paper"
            onSubmit={async (e) => {
              e.preventDefault()
              const data = new FormData(e.currentTarget)
              setBusy(true)
              await send('', {
                name: data.get('name'),
                room: data.get('room'),
                model: data.get('model'),
                delay: Number(data.get('delay')),
                screen: Number(place),
                auto: data.get('mode') === 'auto',
                private: data.has('private'),
              })
              setBusy(false)
            }}
          >
            <h2>Add a player</h2>
            <label>
              Room link or code
              <input
                className="entry"
                name="room"
                required
                autoComplete="off"
                placeholder="https://colonist.io/#…"
              />
            </label>
            <div className="bridge-fields">
              <label>
                Display name
                <input
                  className="entry"
                  name="name"
                  required
                  pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,19}"
                  title="Use up to 20 letters, numbers, underscores or hyphens"
                  placeholder="Mariner"
                  maxLength={20}
                />
              </label>
              <label>
                Think delay (s)
                <input
                  className="entry"
                  name="delay"
                  type="number"
                  defaultValue={2}
                  min={0}
                  max={60}
                  step={0.1}
                  required
                />
              </label>
            </div>
            <label>
              Model
              <select name="model" defaultValue="latest">
                <option value="latest">Trained AI · Default Hard AI</option>
                <option value="medium">Medium · Heuristic</option>
                {setup?.models.map((m) => (
                  <option key={m} value={m}>
                    {m.replace('checkpoints/', '')}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Where it plays
              <select name="screen" value={place} onChange={(e) => setScreen(e.target.value)}>
                <option value="0">Own browser window</option>
                {[1, 2, 3].map((n) => (
                  <option key={n} value={n} disabled={!setup?.ready || occupied(n)}>
                    Hidden screen {n} (WSL){occupied(n) ? ' · Busy' : ''}
                  </option>
                ))}
              </select>
            </label>
            <fieldset>
              <legend>Move control</legend>
              <div className="mode">
                <label>
                  <input type="radio" name="mode" defaultChecked value="auto" />
                  Auto
                </label>
                <label>
                  <input type="radio" name="mode" value="review" />
                  Approve each move
                </label>
              </div>
            </fieldset>
            <label className="consent">
              <input name="private" type="checkbox" required />
              This room is private and everyone agrees to play with AI.
            </label>
            <button
              className="primary"
              disabled={
                busy || offline || checking || (+place > 0 && (!setup?.ready || occupied(+place)))
              }
            >
              Start player <ArrowRight />
            </button>
            <small>
              Colonist restricts automation. Check its{' '}
              <a href="https://colonist.io/terms" target="_blank" rel="noreferrer">
                terms
              </a>{' '}
              and get permission before use.
            </small>
          </form>
          <div className="bridge-fleet" ref={roster}>
            <div className="bridge-row">
              <h2>AI players</h2>
              <span>{players.filter((p) => !p.closed).length} active</span>
            </div>
            {players.length ? (
              players.map((p) => <PlayerCard key={p.id} p={p} send={send} />)
            ) : (
              <div className="harbor">
                <img src="/beacon.svg" alt="" />
                <h3>No players yet</h3>
                <p>Start a player to see its screen, hand and decisions here.</p>
              </div>
            )}
            <section className="bridge-tools">
              <div className="bridge-row">
                <h3>
                  <Monitor />
                  Hidden screen setup
                </h3>
                <button disabled={checking} onClick={check}>
                  <RefreshCw />
                  {checking ? 'Checking…' : 'Refresh'}
                </button>
              </div>
              <p>Keep your mouse and desktop free while the AI plays in Ubuntu.</p>
              <ul>
                {(['wsl', 'ubuntu', 'ready'] as const).map((key, i) => (
                  <li key={key}>
                    {setup?.[key] ? <CheckCircle2 /> : <Circle />}
                    <span className="sr-only">{setup?.[key] ? 'Ready' : 'Unavailable'}</span>
                    {['WSL', 'Ubuntu', 'Bridge tools'][i]}
                  </li>
                ))}
              </ul>
              {setup?.error && <p>{setup.error}</p>}
              {setup && !setup.ready && (
                <button
                  className="glass"
                  disabled={checking}
                  onClick={() => send('/setup/' + (setup.ubuntu ? 'setup' : 'install'))}
                >
                  {setup.ubuntu ? 'Set up Ubuntu' : 'Install WSL and Ubuntu'} <ExternalLink />
                </button>
              )}
              {terminal && (
                <p role="status">
                  Finish in the terminal, then refresh setup. Enter passwords only in Ubuntu.
                </p>
              )}
            </section>
          </div>
        </div>
      </main>
    </>
  )
}
