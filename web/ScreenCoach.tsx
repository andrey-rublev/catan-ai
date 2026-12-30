import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { MonitorUp, PictureInPicture2, Square } from 'lucide-react'
import { Board } from './Board'
import { ResourceIcon } from './ResourceIcon'
import { advise, look, snap, ticker, type Advice, type Now, type Sight } from './screenApi'
import { cardNames, kinds, paints } from './tableApi'
import { palette, Stepper } from './TableSetup'
import './tablemode.css'
import './screencoach.css'

type Floating = { requestWindow(size: { width: number; height: number }): Promise<Window> }
const floating = (window as unknown as { documentPictureInPicture?: Floating })
  .documentPictureInPicture
const nothing = [0, 0, 0, 0, 0]
const choices: [Now, string][] = [
  ['main', 'My normal turn'],
  ['robber', 'Move the robber'],
  ['discard', 'Discard half'],
]
const percent = (x: number) => Math.round(x * 100) + '%'

function Moves({ sight, advice }: { sight: Sight; advice?: Advice }) {
  const mine = sight.turn === sight.me
  if (!advice)
    return (
      <p className="muted" role="status">
        Thinking about this position…
      </p>
    )
  return (
    <>
      <h2>{advice.ahead ? 'If it were your turn now' : 'Your best moves'}</h2>
      {advice.moves.length ? (
        <ol className="moves">
          {advice.moves.map((m, i) => (
            <li key={m.id} className="move">
              <span className="rank">{i + 1}</span>
              <span>
                {m.label}
                {m.reason && <small>{m.reason}</small>}
              </span>
              {m.chance !== null && (
                <b>
                  {percent(m.chance)}
                  <span className="sr-only"> chance to win</span>
                </b>
              )}
            </li>
          ))}
        </ol>
      ) : (
        <p>{advice.note ?? 'No move to suggest right now.'}</p>
      )}
      {advice.chances && (
        <div className="chances">
          <h3>Win chances</h3>
          {sight.players.map((name, i) => (
            <div key={name}>
              <span>{i === sight.me ? `You (${name})` : name}</span>
              <span className="bar" aria-hidden="true">
                <i
                  style={{
                    width: percent(advice.chances![i]),
                    background: paints[sight.colors[i]],
                  }}
                />
              </span>
              <b>{percent(advice.chances![i])}</b>
            </div>
          ))}
        </div>
      )}
      {mine && (
        <p className="muted">Chosen by {advice.source}. Roll first if you have not rolled yet.</p>
      )}
    </>
  )
}

export function ScreenCoach() {
  const [agreed, setAgreed] = useState(false)
  const [stream, setStream] = useState<MediaStream>()
  const [error, setError] = useState('')
  const [unclear, setUnclear] = useState('')
  const [sight, setSight] = useState<Sight>()
  const [advice, setAdvice] = useState<Advice>()
  const [now, setNow] = useState<Now>('main')
  const [dev, setDev] = useState(nothing)
  const [pop, setPop] = useState<Window>()
  const video = useRef<HTMLVideoElement>(null)
  const wish = useRef({ now, dev })
  wish.current = { now, dev }

  const stop = useCallback(() => {
    setStream((old) => {
      old?.getTracks().forEach((track) => track.stop())
      return undefined
    })
    setSight(undefined)
    setAdvice(undefined)
    setUnclear('')
  }, [])

  async function share() {
    setError('')
    if (!navigator.mediaDevices?.getDisplayMedia)
      return setError('This browser cannot share a window. Open Catan AI on a computer.')
    try {
      const next = await navigator.mediaDevices.getDisplayMedia({
        audio: false,
        video: { frameRate: 4 },
        selfBrowserSurface: 'exclude',
      } as DisplayMediaStreamOptions)
      next.getVideoTracks()[0].addEventListener('ended', stop)
      setStream(next)
    } catch (reason) {
      if ((reason as DOMException).name !== 'NotAllowedError')
        setError('The window could not be shared. Try again.')
    }
  }

  useEffect(() => {
    if (!stream) return
    const canvas = document.createElement('canvas')
    let busy = false
    let open = true
    let seen = ''
    let asked = ''
    video.current!.srcObject = stream
    void video.current!.play().catch(() => {})
    const stopClock = ticker(1000, async () => {
      if (busy || !video.current) return
      busy = true
      try {
        const picture = snap(video.current, canvas)
        if (!picture) return
        const found = await look(picture, wish.current.now, wish.current.dev)
        if (!open) return
        setError('')
        if ('unclear' in found) {
          setUnclear(found.unclear)
          return
        }
        setUnclear('')
        // Cards and pieces move. Only judge a position that stays the same for two pictures.
        const settled = found.key === seen
        seen = found.key
        if (!settled || asked === found.key) return
        asked = found.key
        setSight(found)
        setAdvice(undefined)
        const result = await advise(found.key)
        if (open) setAdvice(result)
      } catch (reason) {
        asked = ''
        if (open) setError((reason as Error).message)
      } finally {
        busy = false
      }
    })
    return () => {
      open = false
      stopClock()
    }
  }, [stream])

  useEffect(() => () => stream?.getTracks().forEach((track) => track.stop()), [stream])
  useEffect(() => {
    document.title = 'Coach for your screen · Catan AI'
  }, [])

  async function float() {
    try {
      const small = await floating!.requestWindow({ width: 400, height: 620 })
      for (const node of document.querySelectorAll('style, link[rel="stylesheet"]'))
        small.document.head.append(node.cloneNode(true))
      small.document.documentElement.lang = 'en'
      small.document.title = 'Catan AI coach'
      small.addEventListener('pagehide', () => setPop(undefined))
      setPop(small)
    } catch {
      setError('The small window could not be opened.')
    }
  }

  const mine = sight?.turn === sight?.me
  const panel = (
    <section className="coach-panel" aria-live="polite">
      {error && (
        <p role="alert" className="coach-alert">
          {error}
        </p>
      )}
      {unclear && (
        <p className="coach-alert" role="status">
          {unclear}
          {sight && ' The advice below is for the last position I could read.'}
        </p>
      )}
      {sight ? (
        <>
          <p className="coach-turn">
            <i className="dot" style={{ background: paints[sight.colors[sight.turn]] }} />
            {mine ? 'Your turn' : `${sight.players[sight.turn]} is playing`}
          </p>
          <Moves sight={sight} advice={advice} />
          {sight.notes.map((note) => (
            <p key={note} className="muted">
              {note}
            </p>
          ))}
        </>
      ) : (
        !unclear && !error && <p role="status">Looking for the board…</p>
      )}
    </section>
  )

  return (
    <div className="table-mode screen-coach">
      <header>
        <a className="brand" href="/" aria-label="Catan AI home">
          <img src="/crest.svg" alt="" />
          Catan AI
        </a>
        {stream && (
          <span className="coach-tools">
            {floating && !pop && (
              <button className="glass" onClick={float}>
                <PictureInPicture2 size={18} /> Keep on top
              </button>
            )}
            <button className="glass" onClick={stop}>
              <Square size={16} /> Stop
            </button>
          </span>
        )}
      </header>
      {!stream ? (
        <main className="coach-start">
          <h1>Coach for your screen</h1>
          <p>
            Share the window with your game. Catan AI reads the board and your cards, and shows your
            three best moves.
          </p>
          <ul>
            <li>It never clicks anything. You make every move yourself.</li>
            <li>Pictures stay on this computer and are not saved.</li>
            <li>
              It works on the normal island with 19 tiles. Keep the game window large, at least
              1,700 pixels wide.
            </li>
          </ul>
          <label className="coach-agree">
            <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
            I play against bots, or every player knows about the coach and agreed
          </label>
          {error && (
            <p role="alert" className="coach-alert">
              {error}
            </p>
          )}
          <button className="primary" disabled={!agreed} onClick={share}>
            <MonitorUp /> Share the game window
          </button>
        </main>
      ) : (
        <main className="coach-live">
          <div className="coach-map" style={palette(sight?.colors ?? [])}>
            {sight ? (
              <Board
                board={sight.board}
                state={{
                  player: sight.me,
                  seats: sight.players,
                  colors: sight.players.map((_, i) => i),
                  owners: sight.owners,
                  roads: sight.roads,
                  buildings: sight.buildings,
                  robber: sight.robber,
                  roll: null,
                  people: sight.players,
                }}
                hints={advice?.moves ?? []}
              />
            ) : (
              <p className="coach-empty">Your island appears here once I can read it.</p>
            )}
          </div>
          <aside>
            {pop ? <p>The coach is in the small window.</p> : panel}
            {sight && (
              <div className="coach-hand">
                <h3>Your cards</h3>
                <p>
                  {sight.hand.some(Boolean)
                    ? sight.hand.map(
                        (n, r) =>
                          n > 0 && (
                            <span key={r} className={'chip r' + r}>
                              <ResourceIcon id={r} />
                              <span className="sr-only">{kinds[r]}</span> {n}
                            </span>
                          ),
                      )
                    : 'None'}
                </p>
                {sight.dev_cards > 0 && (
                  <fieldset>
                    <legend>
                      Which {sight.dev_cards} development cards can you play or count?
                    </legend>
                    {cardNames.map((name, k) => (
                      <Stepper
                        key={name}
                        label={name}
                        value={dev[k]}
                        max={sight.dev_cards}
                        change={(n) => setDev(dev.map((old, i) => (i === k ? n : old)))}
                      />
                    ))}
                  </fieldset>
                )}
              </div>
            )}
            <fieldset className="coach-now">
              <legend>What do you have to do?</legend>
              {choices.map(([id, label]) => (
                <button
                  key={id}
                  aria-pressed={now === id}
                  onClick={() => (setNow(id), setAdvice(undefined))}
                >
                  {label}
                </button>
              ))}
            </fieldset>
          </aside>
        </main>
      )}
      <video ref={video} muted playsInline className="coach-video" aria-hidden="true" />
      {pop &&
        createPortal(
          <div className="table-mode screen-coach floating">{panel}</div>,
          pop.document.body,
        )}
    </div>
  )
}
