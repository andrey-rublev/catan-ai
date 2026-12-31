import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Layers, MonitorUp, PictureInPicture2, Square } from 'lucide-react'
import { Board } from './Board'
import { ResourceIcon } from './ResourceIcon'
import {
  advise,
  look,
  over,
  refused,
  same,
  snap,
  ticker,
  type Advice,
  type Now,
  type Sight,
  type Swap,
} from './screenApi'
import { cardNames, kinds, paints } from './tableApi'
import { palette, Stepper } from './TableSetup'
import './tablemode.css'
import './screencoach.css'

type Floating = { requestWindow(size: { width: number; height: number }): Promise<Window> }
const floating = (window as unknown as { documentPictureInPicture?: Floating })
  .documentPictureInPicture
const nothing = [0, 0, 0, 0, 0]
const choices: [Now, string][] = [
  ['main', 'I have rolled'],
  ['roll', 'I still have to roll'],
  ['robber', 'Move the robber'],
  ['discard', 'Discard half'],
]
const noSwap: Swap = { get: nothing, give: nothing }
const cards = (counts: number[]) =>
  counts.flatMap((n, r) => (n ? [`${n} ${kinds[r].toLowerCase()}`] : [])).join(' and ')
/** What the viewer has to do, as the coach understands it. */
function task(s: Sight) {
  if (s.discard) return `Discard ${s.discard} cards`
  if (s.turn !== s.me) return `${s.players[s.turn]} is playing`
  if (s.phase === 'ROBBER') return 'Your turn: move the robber'
  if (s.phase === 'PRE_ROLL') return 'Your turn: roll the dice'
  return 'Your turn'
}
const percent = (x: number) => Math.round(x * 100) + '%'

function Moves({
  sight,
  advice,
  onRefused,
}: {
  sight: Sight
  advice?: Advice
  onRefused: (give: number[], take: number[]) => void
}) {
  if (!advice)
    return (
      <p className="muted" role="status">
        Thinking about this position…
      </p>
    )
  return (
    <>
      <h2>
        {advice.ahead
          ? 'Plan for your next turn'
          : advice.moves.some((m) => m.kind === 'ACCEPT' || m.kind === 'DECLINE')
            ? 'This offer'
            : advice.moves.length && advice.note
              ? advice.note.replace(/:$/, '')
              : 'Your best moves'}
      </h2>
      {advice.moves.length ? (
        <ol className="moves">
          {advice.moves.map((m, i) => (
            <li key={m.id} className="move">
              <span className="rank">{i + 1}</span>
              <span>
                {m.label}
                {m.reason && <small>{m.reason}</small>}
                {m.kind === 'OFFER' && !advice.ahead && m.event?.give && m.event.take && (
                  <button
                    className="nobody"
                    onClick={() => onRefused(m.event!.give!, m.event!.take!)}
                  >
                    Nobody took it
                  </button>
                )}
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
      {!advice.ahead && <p className="muted">Chosen by {advice.source}</p>}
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
  const [now, setNow] = useState<Now>('auto')
  const [dev, setDev] = useState(nothing)
  const [swap, setSwap] = useState(noSwap)
  const [pop, setPop] = useState<Window>()
  const [above, setAbove] = useState(false)
  const [starting, setStarting] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const wish = useRef({ now, dev, swap })
  const game = useRef('')
  useEffect(() => {
    wish.current = { now, dev, swap }
  }, [now, dev, swap])

  const stop = useCallback(() => {
    setStream((old) => {
      old?.getTracks().forEach((track) => track.stop())
      return undefined
    })
    setSight(undefined)
    setAdvice(undefined)
    setUnclear('')
  }, [])

  async function lay() {
    setError('')
    setStarting(true)
    try {
      setAbove((await over('POST')).running)
    } catch (reason) {
      setError((reason as Error).message)
    } finally {
      setStarting(false)
    }
  }

  // The coach above the game has its own close button, and may have been started before this page opened.
  useEffect(() => {
    let open = true
    const ask = () =>
      over('GET')
        .then((now) => {
          if (!open) return
          setAbove(now.running)
          if (above && now.error) setError(now.error)
        })
        .catch(() => open && setAbove(false))
    void ask()
    const clock = above ? setInterval(ask, 1500) : undefined
    return () => {
      open = false
      clearInterval(clock)
    }
  }, [above])

  async function share() {
    setError('')
    if (!navigator.mediaDevices?.getDisplayMedia)
      return setError('This browser cannot share a window. Open Catan AI on a computer.')
    try {
      const next = await navigator.mediaDevices.getDisplayMedia({
        audio: false,
        // Without a size, the browser may hand over a shrunken picture.
        video: {
          frameRate: 8,
          width: { ideal: Math.max(1920, Math.round(screen.width * devicePixelRatio)) },
          height: { ideal: Math.max(1080, Math.round(screen.height * devicePixelRatio)) },
        },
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
    let calm = false
    let last: ImageData | undefined
    let told = wish.current
    let moment = ''
    let turn = ''
    const watch = (game.current = crypto.randomUUID())
    video.current!.srcObject = stream
    void video.current!.play().catch(() => {})
    const stopClock = ticker(150, async () => {
      if (busy || !video.current) return
      busy = true
      try {
        const picture = snap(video.current, canvas)
        if (!picture) return
        const said = wish.current
        const still = same(last, picture)
        if (still && calm && said === told) return
        last = picture
        told = said
        calm = false
        const found = await look(picture, watch, said.now, said.dev, said.swap)
        if (!open) return
        setError('')
        if ('unclear' in found) {
          calm = still
          setUnclear(found.unclear)
          return
        }
        setUnclear('')
        // What the viewer said by hand holds until the game moves on.
        if (said.dev.reduce((a, b) => a + b) > found.dev_cards && found.held.some(Boolean))
          setDev(found.held) // One was played.
        if (moment && moment !== found.moment) setNow('auto')
        if (turn && turn !== found.turn + '/' + found.hand) setSwap(noSwap)
        moment = found.moment
        turn = found.turn + '/' + found.hand
        // Cards and pieces move. Only judge a position that stays the same for two pictures.
        const settled = found.look === seen
        seen = found.look
        calm = settled
        if (!settled || asked === found.key) return
        asked = found.key
        setSight(found)
        setAdvice(undefined)
        const result = await advise(found.key)
        if (open) setAdvice(result)
      } catch (reason) {
        asked = ''
        calm = false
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

  function nobody(give: number[], take: number[]) {
    refused(game.current, give, take)
      .then(() => {
        wish.current = { ...wish.current } // Look again, although the picture is the same.
      })
      .catch((reason: Error) => setError(reason.message))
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
            {task(sight)}
          </p>
          {mine && sight.rolled === null && (
            <div className="coach-ask" role="group" aria-label="Have you rolled yet?">
              <span>Have you rolled yet?</span>
              <button onClick={() => setNow('main')}>Yes</button>
              <button onClick={() => setNow('roll')}>No</button>
            </div>
          )}
          {sight.offer && (
            <p>
              {sight.players[sight.offer.seat]} offers you {cards(sight.offer.get)} for{' '}
              {cards(sight.offer.give)}.
            </p>
          )}
          <Moves sight={sight} advice={advice} onRefused={nobody} />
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
      {above && !stream ? (
        <main className="coach-start">
          <h1>The coach is over your game</h1>
          <p role="status">
            Switch to your game now. Your best moves appear in a small panel beside the board, and
            gold frames show where to click.
          </p>
          <ul>
            <li>Click a move in the panel to see its place. Drag the panel by its top edge.</li>
            <li>Keep Catan AI open. You can minimize this window.</li>
            <li>To stop, close the panel or use the button here.</li>
          </ul>
          <button
            className="primary"
            onClick={() => over('DELETE').then((s) => setAbove(s.running))}
          >
            <Square /> Stop the coach
          </button>
        </main>
      ) : !stream ? (
        <main className="coach-start">
          <h1>Coach for your screen</h1>
          <p>
            Catan AI reads the board and your cards from the screen, and shows your three best
            moves.
          </p>
          <ul>
            <li>It never clicks anything. You make every move yourself.</li>
            <li>Pictures stay on this computer and are not saved.</li>
            <li>
              Over the game, it looks at the whole screen this window is on. People you share your
              screen with see the game without the coach.
            </li>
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
          <div className="coach-ways">
            <button className="primary" disabled={!agreed || starting} onClick={lay}>
              <Layers /> Show it over my game
            </button>
            <button className="glass" disabled={!agreed} onClick={share}>
              <MonitorUp size={18} /> Use a second screen
            </button>
          </div>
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
              <legend>Is the coach wrong about your turn?</legend>
              {choices.map(([id, label]) => (
                <button
                  key={id}
                  aria-pressed={now === id}
                  onClick={() => setNow(now === id ? 'auto' : id)}
                >
                  {label}
                </button>
              ))}
            </fieldset>
            <details className="coach-swap">
              <summary>Judge a trade the coach did not see</summary>
              {(['get', 'give'] as const).map((side) => (
                <fieldset key={side}>
                  <legend>{side === 'get' ? 'You would get' : 'You would give'}</legend>
                  {kinds.map((name, r) => (
                    <Stepper
                      key={name}
                      label={name}
                      value={swap[side][r]}
                      max={9}
                      change={(n) =>
                        setSwap({
                          ...swap,
                          [side]: swap[side].map((old, i) => (i === r ? n : old)),
                        })
                      }
                    />
                  ))}
                </fieldset>
              ))}
              <button onClick={() => setSwap(noSwap)}>Clear</button>
            </details>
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
