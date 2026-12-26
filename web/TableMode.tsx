import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Camera,
  Check,
  Hand,
  House,
  Link2,
  Mic,
  Pencil,
  Redo2,
  Send,
  Spade,
  Trash2,
  Trophy,
  Undo2,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react'
import { Board } from './Board'
import { Modal } from './Modal'
import { ResourceIcon } from './ResourceIcon'
import { Cards, palette, Stepper, TableSetup } from './TableSetup'
import type { Move } from './types'
import {
  call,
  cardNames,
  forget,
  kinds,
  openLive,
  paints,
  Refusal,
  remember,
  savedTables,
  speak,
  startCamera,
  startMicrophone,
  type Advice,
  type Entry,
  type Happening,
  type Key,
  type Look,
  type Question,
  type Ready,
  type Sensor,
  type Shot,
  type Suggestion,
} from './tableApi'
import './tablemode.css'

/** Something the rules still want to know before they record an entry. */
type Ask = {
  event: Happening
  text: string
  field: string
  options: number[]
  question?: number
}
const empty = [0, 0, 0, 0, 0]
const sum = (cards: number[]) => cards.reduce((a, b) => a + b, 0)
const percent = (p: number) =>
  p > 0 && p < 0.01 ? '<1%' : Math.round(p * 100) + '%'

export function TableMode() {
  const [key, setKey] = useState<Key | null>(() => {
    // A link from another device carries the table after the #, which browsers never send to a server.
    const [id, token] = location.hash.slice(1).split('.')
    if (!id || !token) return null
    history.replaceState(null, '', '/table')
    return { id, token }
  })
  const [first, setFirst] = useState<Shot>()
  const [ready, setReady] = useState<Ready | null>(null)
  const [fresh, setFresh] = useState(false)
  const [saved, setSaved] = useState(savedTables)
  useEffect(() => {
    document.title = 'Tidehold · Table'
    call<Ready>('/ready')
      .then(setReady)
      .catch(() => {})
  }, [])
  const leave = useCallback(() => {
    setKey(null)
    setFresh(false)
    setFirst(undefined)
    setSaved(savedTables())
  }, [])
  return (
    <div className="min-h-dvh table-mode">
      <header>
        <a className="brand" href="/" aria-label="Tidehold home">
          <img src="/crest.svg" alt="" />
          Tidehold
        </a>
        <span>
          <span id="table-live" />
          {key && (
            <button className="glass" onClick={leave}>
              All tables
            </button>
          )}
        </span>
      </header>
      <main>
        {key ? (
          <Play
            key={key.id}
            table={key}
            first={first}
            ready={ready}
            lost={leave}
          />
        ) : fresh || !saved.length ? (
          <TableSetup
            ready={ready}
            back={saved.length ? () => setFresh(false) : undefined}
            done={(k, shot) => {
              remember({ ...k, names: shot.players, time: Date.now() })
              setFirst(shot)
              setKey(k)
              window.scrollTo(0, 0)
            }}
          />
        ) : (
          <section className="paper shelf" aria-label="Your tables">
            <h1>At the table</h1>
            <p>Follow a real game on this screen and get Tidehold’s advice.</p>
            <button className="primary" onClick={() => setFresh(true)}>
              Follow a new game
            </button>
            <h2>Go on with</h2>
            <ul>
              {saved.map((t) => (
                <li key={t.id}>
                  <button className="secondary" onClick={() => setKey(t)}>
                    <b>{t.names.join(', ')}</b>
                    <small>
                      {new Date(t.time).toLocaleString([], {
                        dateStyle: 'medium',
                        timeStyle: 'short',
                      })}
                    </small>
                  </button>
                  <button
                    className="icon"
                    aria-label={
                      'Remove the table of ' +
                      t.names.join(', ') +
                      ' from this list'
                    }
                    onClick={() => (forget(t.id), setSaved(savedTables()))}
                  >
                    <X size={18} />
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </main>
    </div>
  )
}

function Play({
  table,
  first,
  ready,
  lost,
}: {
  table: Key
  first?: Shot
  ready: Ready | null
  lost: () => void
}) {
  const [shot, setShot] = useState(first)
  const [advice, setAdvice] = useState<Advice & { entries?: number }>()
  const [thinking, setThinking] = useState(false)
  const [picked, setPicked] = useState(0)
  const [build, setBuild] = useState<'road' | 'settlement' | 'city' | ''>('')
  const [ask, setAsk] = useState<Ask>()
  const [error, setError] = useState('')
  const [dialog, setDialog] = useState<
    'trade' | 'bank' | 'card' | 'count' | 'link' | 'sense' | ''
  >('')
  const [fix, setFix] = useState<Entry>()
  const [tradeFrom, setTradeFrom] = useState<Question>()
  const [voice, setVoice] = useState(false)
  const [gone, setGone] = useState(false)
  const [offline, setOffline] = useState(false)
  const said = useRef('')

  // The server pushes every change, also those from another phone, the camera or the microphone.
  useEffect(() => {
    let socket: WebSocket
    let timer = 0
    let closed = false
    const open = () => {
      socket = openLive(table, 'screen')
      socket.onmessage = (e) => {
        setOffline(false)
        setShot((old) => {
          const next: Shot = JSON.parse(e.data)
          return old && old.rev > next.rev ? old : next
        })
      }
      socket.onclose = (e) => {
        if (closed) return
        if (e.code === 4004) return setGone(true)
        setOffline(true)
        timer = window.setTimeout(open, 1500)
      }
    }
    open()
    return () => {
      closed = true
      clearTimeout(timer)
      socket.close()
    }
  }, [table])

  const entries = shot?.entries
  const rev = shot?.rev
  useEffect(() => {
    if (rev === undefined) return
    let stale = false
    // Wait a moment, so that quick entries do not each start an analysis.
    const timer = setTimeout(() => {
      setThinking(true)
      call<Advice>(`/${table.id}/advice`, table)
        .then((a) => {
          if (stale) return
          setAdvice({ ...a, entries })
          setPicked(0)
        })
        .catch(() => {})
        .finally(() => !stale && setThinking(false))
    }, 350)
    return () => {
      stale = true
      clearTimeout(timer)
    }
  }, [table, entries, shot?.questions.length, shot?.offer?.text])
  useEffect(() => {
    setBuild('')
    setError('')
  }, [entries])
  useEffect(() => {
    const best = advice?.moves[0]?.label
    if (!voice || !best || said.current === advice.rev + best) return
    said.current = advice.rev + best
    speak(best)
  }, [advice, voice])

  if (gone)
    return (
      <section className="paper shelf">
        <h1>This table is closed</h1>
        <p>The computer that runs Tidehold no longer has it.</p>
        <button className="primary" onClick={() => (forget(table.id), lost())}>
          All tables
        </button>
      </section>
    )
  if (!shot)
    return (
      <p className="table-wait" role="status">
        Opening the table…
      </p>
    )
  const s = shot
  const name = (q: number) => s.players[q]

  async function change(path: string, body: unknown): Promise<boolean> {
    try {
      const next = await call<Shot & { review?: number[] }>(
        `/${table.id}/${path}`,
        table,
        body,
      )
      setShot((old) => (old && old.rev > next.rev ? old : next))
      setAsk(undefined)
      setError(
        next.review?.length
          ? 'Changed. Please look at later entries too: ' +
              next.review
                .map((i) => next.log.find((e) => e.index === i)?.text)
                .join(', ')
          : '',
      )
      return true
    } catch (e) {
      if (
        e instanceof Refusal &&
        e.status !== 'impossible' &&
        path === 'enter'
      ) {
        const { event } = body as { event: Happening }
        setAsk({
          event,
          text: e.message,
          field: e.status === 'needs' ? e.field : '',
          options: e.options,
        })
      } else setError((e as Error).message)
      return false
    }
  }
  const enter = (event: Happening, force = false) =>
    change('enter', { event, force })

  // One question at a time: first what the last tap left open, then what camera or microphone reported.
  const q = s.questions[0]
  const open: Ask | undefined =
    ask ??
    (q && {
      event: { kind: q.kind, seat: q.seat },
      text: q.text,
      field: q.field,
      options: q.options,
      question: q.id,
    })
  const settle = (value?: number | number[]) => {
    if (!open) return
    if (open.question !== undefined)
      void change('answer', { id: open.question, yes: true, value })
    else if (open.field) void enter({ ...open.event, [open.field]: value })
    else void enter(open.event, true)
  }
  const refuse = () => {
    if (open?.question !== undefined)
      void change('answer', { id: open.question, yes: false })
    setAsk(undefined)
  }

  // ---- The island -----------------------------------------------------------------------------------------------
  const setup = s.phase.startsWith('SETUP')
  const piece = setup
    ? s.phase.slice(6).toLowerCase()
    : s.phase === 'FREE_ROAD'
      ? 'road'
      : build
  let targets: Move[] = []
  let place: (site: number) => void = () => {}
  const site = (kind: string, sites: number[]) =>
    sites.map((a) => ({
      id: a,
      kind: 'BUILD_' + kind.toUpperCase(),
      a,
      b: -1,
      label: `${name(s.current_player)}’s ${kind}`,
    }))
  const tiles = (list: number[]) =>
    list.map((a) => ({ id: a, kind: 'MOVE_ROBBER', a, b: -1, label: '' }))
  if (open?.field === 'site') {
    targets = site(open.event.kind, open.options)
    place = settle
  } else if (open?.field === 'tile') {
    targets = tiles(open.options)
    place = settle
  } else if (s.phase === 'ROBBER') {
    targets = tiles(s.sites.robber)
    place = (tile) => void enter({ kind: 'robber', tile })
  } else if (piece) {
    targets = site(piece, s.sites[piece as 'road'])
    place = (at) => void enter({ kind: piece, site: at })
  }
  const pins =
    !build && !open && advice?.entries === s.entries ? advice.moves : []
  const actor =
    s.phase === 'DISCARD'
      ? s.pending
          .map((n, i) => (n ? name(i) : ''))
          .filter(Boolean)
          .join(' and ')
      : name(s.current_player)
  const headline: Record<string, string> = {
    SETUP_SETTLEMENT: 'places a settlement',
    SETUP_ROAD: 'places a road',
    PRE_ROLL: 'rolls the dice',
    DISCARD:
      s.pending.filter(Boolean).length > 1
        ? 'discard half their cards'
        : 'discards half their cards',
    ROBBER: 'moves the robber',
    MAIN: 'rolled ' + s.dice_roll,
    FREE_ROAD: `places ${s.free_roads > 1 ? 'two free roads' : 'a free road'}`,
    OVER: 'won the game',
  }

  return (
    <div className="table-play" style={palette(s.colors)}>
      <h1 className="sr-only">Game of {s.players.join(', ')}</h1>
      <div className="column middle">
        <section className="table-board" aria-label="The table">
          <div className="turn" role="status">
            <strong>
              {s.phase === 'OVER' && s.winner !== null ? name(s.winner) : actor}
            </strong>{' '}
            {headline[s.phase]}
            {offline && <p>Connection lost. Trying again…</p>}
          </div>
          <Board
            board={s.board}
            state={{
              player: null,
              people: s.players,
              seats: s.players,
              colors: [0, 1, 2, 3],
              roll:
                s.phase === 'MAIN' && s.dice_roll
                  ? { rev: s.rev, total: s.dice_roll, gains: [] }
                  : null,
              owners: s.owners,
              roads: s.roads,
              buildings: s.buildings,
              robber: s.robber,
            }}
            moves={targets}
            choose={([m]) => place(m.a)}
            hints={pins.filter(
              (m) => m.kind.startsWith('BUILD_') || m.kind === 'MOVE_ROBBER',
            )}
            selected={0}
          />
        </section>
        <Sensors
          table={table}
          shot={s}
          ready={ready}
          setError={setError}
          dialog={dialog === 'sense'}
          close={() => setDialog('')}
        />
      </div>
      <div className="column right">
        <section className="table-entry" aria-label="What happened">
          {open && (
            <Prompt
              key={open.text}
              ask={open}
              heard={ask ? undefined : q}
              shot={s}
              settle={settle}
              refuse={refuse}
              trade={() => {
                setTradeFrom(q)
                setDialog(
                  (ask?.event.kind ?? q?.kind) === 'bank' ? 'bank' : 'trade',
                )
              }}
            />
          )}
          {error && (
            <p role="alert" className="table-error">
              {error}
              <button
                className="icon"
                aria-label="Close"
                onClick={() => setError('')}
              >
                <X size={16} />
              </button>
            </p>
          )}
          <div className="panel entry-pad">
            <Pad
              shot={s}
              build={build}
              setBuild={setBuild}
              enter={enter}
              open={setDialog}
            />
            <div className="entry-tools">
              <button
                className="secondary"
                disabled={!s.entries}
                onClick={() => void change('undo', {})}
              >
                <Undo2 size={18} /> Undo
              </button>
              <button
                className="secondary"
                disabled={!s.can_redo}
                onClick={() => void change('redo', {})}
              >
                <Redo2 size={18} /> Redo
              </button>
              <button className="secondary" onClick={() => setDialog('count')}>
                <Hand size={18} /> Count cards
              </button>
            </div>
            <Say
              send={(text) => call(`/${table.id}/say`, table, { text })}
              fail={setError}
            />
          </div>
          {s.uncounted.length > 0 && (
            <p className="panel check">
              I lost track of how many cards{' '}
              {s.uncounted.map(name).join(' and ')}{' '}
              {s.uncounted.length > 1 ? 'have' : 'has'}.{' '}
              <button onClick={() => setDialog('count')}>Count them</button>
            </p>
          )}
        </section>
        <section
          className="table-advice panel"
          aria-label="Advice"
          aria-busy={thinking}
        >
          <h2>
            For {name(s.me)}
            <button
              className="icon"
              aria-pressed={voice}
              aria-label="Read the best move aloud"
              title="Read the best move aloud"
              onClick={() => setVoice(!voice)}
            >
              {voice ? <Volume2 size={18} /> : <VolumeX size={18} />}
            </button>
          </h2>
          <Moves
            advice={advice}
            thinking={thinking}
            picked={picked}
            pick={setPicked}
            record={(e) => void enter(e)}
          />
          {advice?.chances && <Chances shot={s} chances={advice.chances} />}
        </section>
      </div>
      <div className="column left">
        <section className="table-people panel" aria-label="Players">
          <h2>Players</h2>
          {s.players.map((p, i) => (
            <Person key={i} shot={s} seat={i} name={p} />
          ))}
          <div className="bank-line">
            <span>Bank</span>
            {s.bank.map((n, r) => (
              <span key={r} className={'chip r' + r} title={kinds[r]}>
                <ResourceIcon id={r} />
                <span className="sr-only">{kinds[r]}</span> {n}
              </span>
            ))}
            <span>{s.deck_size} cards in the deck</span>
          </div>
        </section>
        <section className="table-log panel" aria-label="Log">
          <h2>
            What happened
            <span>
              <button
                className="icon"
                aria-label="Open on another device"
                title="Open on another device"
                onClick={() => setDialog('link')}
              >
                <Link2 size={18} />
              </button>
              <button
                className="icon"
                aria-label="Camera and microphone"
                title="Camera and microphone"
                onClick={() => setDialog('sense')}
              >
                <Camera size={18} />
              </button>
            </span>
          </h2>
          {s.notes.length > 0 && <Heard notes={s.notes} />}
          <ol tabIndex={0} aria-label="Entries, newest first">
            {[...s.log].reverse().map((e) => (
              <li key={e.index}>
                <span>
                  {e.text}
                  {(e.source !== 'manual' || e.implied || e.forced) && (
                    <small>
                      {e.implied
                        ? 'assumed'
                        : e.forced
                          ? 'recorded although the rules disagree'
                          : { camera: 'seen', voice: 'heard', manual: '' }[
                              e.source
                            ] + (e.also.length ? ' and confirmed' : '')}
                    </small>
                  )}
                </span>
                <button
                  className="icon"
                  aria-label={'Correct: ' + e.text}
                  onClick={() => setFix(e)}
                >
                  <Pencil size={15} />
                </button>
              </li>
            ))}
            {!s.log.length && (
              <li>
                Nothing yet. Tap the island to place the first settlement.
              </li>
            )}
          </ol>
        </section>
      </div>

      {(dialog === 'trade' || dialog === 'bank') && (
        <TradeDialog
          shot={s}
          bank={dialog === 'bank'}
          close={() => (setDialog(''), setTradeFrom(undefined))}
          send={async (event) => {
            const from = tradeFrom
            setDialog('')
            setTradeFrom(undefined)
            setAsk(undefined)
            if (from) await change('answer', { id: from.id, yes: false })
            void enter(event)
          }}
        />
      )}
      {dialog === 'card' && (
        <Modal title="Play a card" close={() => setDialog('')}>
          <div className="choice-list">
            {['knight', 'road_building', 'plenty', 'monopoly'].map(
              (kind, i) => (
                <button
                  key={kind}
                  className="secondary"
                  onClick={() => {
                    setDialog('')
                    void enter({ kind })
                  }}
                >
                  {cardNames[i]}
                </button>
              ),
            )}
          </div>
        </Modal>
      )}
      {dialog === 'count' && (
        <CountDialog
          shot={s}
          close={() => setDialog('')}
          send={(event) => (setDialog(''), void enter(event, true))}
        />
      )}
      {dialog === 'link' && (
        <LinkDialog table={table} close={() => setDialog('')} />
      )}
      {fix && (
        <FixDialog
          entry={fix}
          close={() => setFix(undefined)}
          send={(event) => (
            setFix(undefined),
            void change('correct', { index: fix.index, event })
          )}
        />
      )}
    </div>
  )
}

function Pad({
  shot: s,
  build,
  setBuild,
  enter,
  open,
}: {
  shot: Shot
  build: string
  setBuild: (b: 'road' | 'settlement' | 'city' | '') => void
  enter: (e: Happening) => Promise<boolean>
  open: (d: 'trade' | 'bank' | 'card') => void
}) {
  const [mine, setMine] = useState(empty)
  const who = s.players[s.current_player]
  if (s.phase === 'OVER') return <p>The game is over. Undo if that is wrong.</p>
  if (
    s.phase.startsWith('SETUP') ||
    s.phase === 'ROBBER' ||
    s.phase === 'FREE_ROAD'
  )
    return (
      <p>
        Tap the{' '}
        {s.phase === 'ROBBER'
          ? 'tile where the robber went'
          : 'place on the island'}
        .
      </p>
    )
  if (s.phase === 'PRE_ROLL')
    return (
      <>
        <h2>What did {who} roll?</h2>
        <Numbers pick={(total) => void enter({ kind: 'roll', total })} />
        <button
          className="secondary wide"
          onClick={() => void enter({ kind: 'knight' })}
        >
          {who} played a knight first
        </button>
      </>
    )
  if (s.phase === 'DISCARD')
    return (
      <>
        {s.pending.map((n, i) =>
          !n ? null : i === s.me ? (
            <div key={i} className="grid gap-3">
              <h2>
                {s.players[i]} discards {n}
              </h2>
              <Cards value={mine} max={s.hand} change={setMine} />
              <button
                className="primary"
                disabled={sum(mine) !== n}
                onClick={() =>
                  void enter({ kind: 'discard', seat: i, cards: mine }).then(
                    (ok) => ok && setMine(empty),
                  )
                }
              >
                {sum(mine) === n ? 'Discarded' : `${n - sum(mine)} to go`}
              </button>
            </div>
          ) : (
            <button
              key={i}
              className="secondary wide"
              onClick={() => void enter({ kind: 'discard', seat: i })}
            >
              {s.players[i]} discarded {n} cards
            </button>
          ),
        )}
      </>
    )
  return (
    <>
      <h2>What did {who} do?</h2>
      <div className="pad">
        {(['road', 'settlement', 'city'] as const).map((p) => (
          <button
            key={p}
            className="secondary"
            aria-pressed={build === p}
            disabled={!s.sites[p].length}
            onClick={() => setBuild(build === p ? '' : p)}
          >
            <House size={18} /> {p[0].toUpperCase() + p.slice(1)}
          </button>
        ))}
        <button
          className="secondary"
          onClick={() => void enter({ kind: 'buy' })}
        >
          <Spade size={18} /> Buy card
        </button>
        <button className="secondary" onClick={() => open('card')}>
          <Spade size={18} /> Play card
        </button>
        <button className="secondary" onClick={() => open('trade')}>
          Trade
        </button>
        <button className="secondary" onClick={() => open('bank')}>
          Bank
        </button>
        <button className="primary" onClick={() => void enter({ kind: 'end' })}>
          End turn
        </button>
      </div>
      {build && <p role="status">Tap where the {build} went.</p>}
      {s.offer && <OfferLine shot={s} enter={enter} />}
    </>
  )
}

function Numbers({ pick }: { pick: (n: number) => void }) {
  return (
    <div className="numbers">
      {Array.from({ length: 11 }, (_, i) => i + 2).map((n) => (
        <button
          key={n}
          className={n === 7 ? 'seven' : n === 6 || n === 8 ? 'hot' : ''}
          onClick={() => pick(n)}
        >
          {n}
        </button>
      ))}
    </div>
  )
}

function OfferLine({
  shot: s,
  enter,
}: {
  shot: Shot
  enter: (e: Happening) => Promise<boolean>
}) {
  const offer = s.offer!
  const others = s.players
    .map((_, i) => i)
    .filter(
      (i) =>
        i !== offer.seat &&
        (offer.seat === s.turn_player || i === s.turn_player),
    )
  return (
    <div className="offer">
      <p>{offer.text}. Who took it?</p>
      <div className="answers">
        {sum(offer.give) > 0 &&
          sum(offer.take) > 0 &&
          others.map((i) => (
            <button
              key={i}
              className="secondary"
              onClick={() =>
                void enter({
                  kind: 'trade',
                  seat: offer.seat,
                  partner: i,
                  give: offer.give,
                  take: offer.take,
                })
              }
            >
              {s.players[i]}
            </button>
          ))}
        <button
          className="secondary"
          onClick={() => void enter({ kind: 'decline', seat: others[0] })}
        >
          Nobody
        </button>
      </div>
    </div>
  )
}

function Say({
  send,
  fail,
}: {
  send: (text: string) => Promise<{ heard: { text: string }[] }>
  fail: (e: string) => void
}) {
  const [text, setText] = useState('')
  return (
    <form
      className="say"
      onSubmit={(e) => {
        e.preventDefault()
        if (!text.trim()) return
        send(text)
          .then((r) =>
            r.heard.length
              ? setText('')
              : fail('I did not find a move in that.'),
          )
          .catch((e) => fail(e.message))
      }}
    >
      <input
        className="entry"
        aria-label="Type what somebody said"
        placeholder="Or type it: “two sheep for an ore”"
        maxLength={300}
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <button className="secondary" aria-label="Send">
        <Send size={18} />
      </button>
    </form>
  )
}

function Prompt({
  ask,
  heard,
  shot: s,
  settle,
  refuse,
  trade,
}: {
  ask: Ask
  heard?: Question
  shot: Shot
  settle: (value?: number | number[]) => void
  refuse: () => void
  trade: () => void
}) {
  const kind = ask.event.kind
  const [cards, setCards] = useState(empty)
  const [amounts, setAmounts] = useState(
    ask.field === 'amounts' ? ask.options : [],
  )
  const [total, setTotal] = useState(
    kind === 'recount' ? s.card_counts[ask.event.seat ?? s.current_player] : 0,
  )
  const need =
    kind === 'plenty'
      ? 2
      : kind === 'discard'
        ? s.pending[ask.event.seat ?? s.me]
        : 0
  const choice = (
    labels: (n: number) => React.ReactNode,
    extra?: React.ReactNode,
  ) => (
    <div className="answers">
      {ask.options.map((n) => (
        <button key={n} className="secondary" onClick={() => settle(n)}>
          {labels(n)}
        </button>
      ))}
      {extra}
    </div>
  )
  let body: React.ReactNode
  if (ask.field === 'total' && kind === 'roll') body = <Numbers pick={settle} />
  else if (ask.field === 'total')
    body = (
      <>
        <Stepper label="Cards" value={total} max={95} change={setTotal} />
        <button className="primary" onClick={() => settle(total)}>
          Record
        </button>
      </>
    )
  else if (ask.field === 'site' || ask.field === 'tile')
    body = <p>Tap the place on the island.</p>
  else if (['victim', 'partner', 'seat'].includes(ask.field))
    body = choice(
      (n) => (n < 0 ? 'Nobody' : s.players[n]),
      ask.field === 'victim' && (
        <button className="secondary" onClick={() => settle(-1)}>
          Nobody
        </button>
      ),
    )
  else if (
    ask.field === 'resource' ||
    (ask.field === 'card' && kind === 'robber')
  )
    body = choice((n) => (
      <>
        <ResourceIcon id={n} size={18} /> {kinds[n]}
      </>
    ))
  else if (ask.field === 'card') body = choice((n) => cardNames[n])
  else if (ask.field === 'cards' && need)
    body = (
      <>
        <Cards value={cards} change={setCards} />
        <button
          className="primary"
          disabled={sum(cards) !== need}
          onClick={() => settle(cards)}
        >
          Record
        </button>
      </>
    )
  else if (ask.field === 'cards')
    body = (
      <button className="primary" onClick={trade}>
        Choose the cards
      </button>
    )
  else if (ask.field === 'amounts')
    body = (
      <>
        {s.players.map(
          (p, i) =>
            i !== (ask.event.seat ?? s.current_player) && (
              <Stepper
                key={i}
                label={p}
                value={amounts[i]}
                change={(n) => setAmounts(amounts.with(i, n))}
              />
            ),
        )}
        <button
          className="primary"
          onClick={() =>
            settle(amounts.with(ask.event.seat ?? s.current_player, 0))
          }
        >
          Record
        </button>
      </>
    )
  else
    body = (
      <button className="primary" onClick={() => settle()}>
        <Check /> {heard ? 'Yes' : 'Record it anyway'}
      </button>
    )
  return (
    <div className="panel prompt" role="group" aria-label="Question">
      {heard && (
        <small>
          {heard.source === 'camera' ? <Camera size={15} /> : <Mic size={15} />}
          {heard.source === 'camera'
            ? 'I saw something'
            : heard.heard
              ? `I heard “${heard.heard}”`
              : 'I heard something'}
        </small>
      )}
      <h2 aria-live="assertive">{ask.text}</h2>
      {heard && !ask.field && !ask.text.startsWith(heard.what) && (
        <p>{heard.what}</p>
      )}
      {body}
      <button className="secondary wide" onClick={refuse}>
        {heard ? 'No, ignore it' : 'Cancel'}
      </button>
    </div>
  )
}

function Moves({
  advice,
  thinking,
  picked,
  pick,
  record,
}: {
  advice?: Advice
  thinking: boolean
  picked: number
  pick: (i: number) => void
  record: (e: Happening) => void
}) {
  if (!advice) return <p role="status">Thinking…</p>
  if (!advice.moves.length)
    return <p role="status">{advice.note ?? 'No advice right now.'}</p>
  const line = (m: Suggestion, i: number) => (
    <li key={m.id}>
      <button
        className="move"
        aria-expanded={picked === i}
        onClick={() => pick(i)}
      >
        <b className="rank">{i + 1}</b>
        <span>{m.label}</span>
        {m.chance !== null && <b>{percent(m.chance)}</b>}
      </button>
      {picked === i && (
        <div className="why">
          <p>{m.reason}</p>
          {m.event && (
            <button className="secondary" onClick={() => record(m.event!)}>
              <Check size={18} /> Done on the table
            </button>
          )}
        </div>
      )}
    </li>
  )
  return (
    <>
      <ol className={'moves' + (thinking ? ' stale' : '')}>
        {advice.moves.slice(0, 4).map(line)}
      </ol>
      <small>
        {advice.source}
        {advice.moves[0].chance !== null &&
          '’s own pick comes first. The numbers are rough chances to win.'}
        {thinking && ' · thinking about the new position…'}
      </small>
    </>
  )
}

function Chances({ shot: s, chances }: { shot: Shot; chances: number[] }) {
  return (
    <div className="chances">
      <h3>Win chances</h3>
      {s.players.map((p, i) => (
        <div key={i}>
          <span>{p}</span>
          <span className="bar" aria-hidden="true">
            <i
              style={{
                width: chances[i] * 100 + '%',
                background: paints[s.colors[i]],
              }}
            />
          </span>
          <b>{percent(chances[i])}</b>
        </div>
      ))}
    </div>
  )
}

function Person({
  shot: s,
  seat: i,
  name,
}: {
  shot: Shot
  seat: number
  name: string
}) {
  const known = s.hands[i]
  const mine = i === s.me
  const some = (n: number, word: string) =>
    n > 0 && `${n} ${word}${n === 1 ? '' : 's'}`
  const facts = [
    some(s.card_counts[i], 'card') || 'no cards',
    some(s.dev_counts[i], 'development card'),
    some(s.knights[i], 'knight'),
    'road ' + s.road_lengths[i],
    s.longest_road === i && 'longest road',
    s.largest_army === i && 'largest army',
  ].filter(Boolean)
  return (
    <div className={'person' + (s.turn_player === i ? ' active' : '')}>
      <p>
        <i className="dot" style={{ background: paints[s.colors[i]] }} />
        <strong>{name}</strong>
        <span className="points">
          <Trophy size={15} /> {s.points[i]}
          <span className="sr-only"> points</span>
        </span>
      </p>
      <small>{facts.join(' · ')}</small>
      {s.card_counts[i] > 0 && (
        <div className="known">
          {kinds.map((r, k) => {
            const low = mine ? s.hand[k] : known.sure[k]
            const high = mine ? s.hand[k] : known.most[k]
            if (!high) return null
            return (
              <span
                key={r}
                className={'chip r' + k + (low ? '' : ' maybe')}
                title={low === high ? `${low} ${r}` : `${low} to ${high} ${r}`}
              >
                <ResourceIcon id={k} />
                <span className="sr-only">{r}</span>{' '}
                {low === high ? low : `${low}–${high}`}
              </span>
            )
          })}
        </div>
      )}
    </div>
  )
}

function Heard({ notes }: { notes: Shot['notes'] }) {
  const last = notes.at(-1)!
  const became: Record<string, string> = {
    recorded: 'recorded',
    confirmed: 'matches the log',
    asked: 'waiting for you',
    ignored: 'not used',
  }
  return (
    <p className="last-heard" role="status">
      {last.source === 'camera' ? <Camera size={15} /> : <Mic size={15} />}
      <span>
        “{last.text}” · {became[last.result]}
      </span>
    </p>
  )
}

function TradeDialog({
  shot: s,
  bank,
  close,
  send,
}: {
  shot: Shot
  bank: boolean
  close: () => void
  send: (e: Happening) => void
}) {
  const [give, setGive] = useState(empty)
  const [take, setTake] = useState(empty)
  const [partner, setPartner] = useState(-1)
  const me = s.turn_player
  const rates = s.trade_rates[me]
  const [paid, setPaid] = useState(0)
  const [got, setGot] = useState(1)
  if (bank)
    return (
      <Modal title={s.players[me] + ' and the bank'} close={close}>
        <div className="grid gap-4">
          {(
            [
              ['Gave', paid, setPaid],
              ['Got', got, setGot],
            ] as const
          ).map(([title, value, set], row) => (
            <fieldset key={title} className="seen">
              <legend>{title}</legend>
              <div className="answers">
                {kinds.map((k, r) => (
                  <button
                    key={k}
                    className={'brush r' + r}
                    aria-pressed={value === r}
                    onClick={() => set(r)}
                  >
                    <ResourceIcon id={r} size={18} />
                    <span>{row ? k : rates[r] + ' ' + k}</span>
                  </button>
                ))}
              </div>
            </fieldset>
          ))}
          <button
            className="primary"
            disabled={paid === got}
            onClick={() =>
              send({
                kind: 'bank',
                give: empty.with(paid, rates[paid]),
                take: empty.with(got, 1),
              })
            }
          >
            Record the swap
          </button>
        </div>
      </Modal>
    )
  const others = s.players.map((_, i) => i).filter((i) => i !== me)
  const both = sum(give) > 0 && sum(take) > 0
  return (
    <Modal title={s.players[me] + ' trades'} close={close}>
      <div className="grid gap-4">
        <fieldset className="seen">
          <legend>{s.players[me]} gives</legend>
          <Cards value={give} change={setGive} />
        </fieldset>
        <fieldset className="seen">
          <legend>{s.players[me]} gets</legend>
          <Cards value={take} change={setTake} />
        </fieldset>
        <fieldset className="seen">
          <legend>With</legend>
          <div className="who">
            {others.map((i) => (
              <button
                key={i}
                aria-pressed={partner === i}
                onClick={() => setPartner(partner === i ? -1 : i)}
              >
                <i
                  className="dot"
                  style={{ background: paints[s.colors[i]] }}
                />
                {s.players[i]}
              </button>
            ))}
          </div>
        </fieldset>
        <button
          className="primary"
          disabled={partner < 0 || !both}
          onClick={() => send({ kind: 'trade', seat: me, partner, give, take })}
        >
          They traded
        </button>
        <button
          className="secondary"
          disabled={!both}
          onClick={() =>
            send({
              kind: 'offer',
              seat: me,
              partner: partner < 0 ? null : partner,
              give,
              take,
            })
          }
        >
          Only an offer so far
        </button>
      </div>
    </Modal>
  )
}

function CountDialog({
  shot: s,
  close,
  send,
}: {
  shot: Shot
  close: () => void
  send: (e: Happening) => void
}) {
  const [seat, setSeat] = useState(s.uncounted[0] ?? s.me)
  const [cards, setCards] = useState(s.hand)
  const [total, setTotal] = useState(s.card_counts[seat])
  return (
    <Modal title="Count cards" close={close}>
      <div className="grid gap-4">
        <p>If the log and the table disagree, enter what is really there.</p>
        <div className="who" role="group" aria-label="Whose cards">
          {s.players.map((p, i) => (
            <button
              key={i}
              aria-pressed={seat === i}
              onClick={() => (setSeat(i), setTotal(s.card_counts[i]))}
            >
              <i className="dot" style={{ background: paints[s.colors[i]] }} />
              {p}
            </button>
          ))}
        </div>
        {seat === s.me ? (
          <Cards value={cards} change={setCards} />
        ) : (
          <Stepper
            label="Cards in hand"
            value={total}
            max={95}
            change={setTotal}
          />
        )}
        <button
          className="primary"
          onClick={() =>
            send({
              kind: 'recount',
              seat,
              ...(seat === s.me ? { cards } : { total }),
            })
          }
        >
          This is right
        </button>
      </div>
    </Modal>
  )
}

function FixDialog({
  entry,
  close,
  send,
}: {
  entry: Entry
  close: () => void
  send: (e: Happening | null) => void
}) {
  return (
    <Modal title="Correct an entry" close={close}>
      <div className="grid gap-4">
        <p>
          <b>{entry.text}</b>
        </p>
        {entry.kind === 'roll' && (
          <>
            <p>It was really:</p>
            <Numbers
              pick={(total) => send({ kind: 'roll', seat: entry.seat, total })}
            />
          </>
        )}
        <p>Everything after it is worked out again.</p>
        <button className="secondary" onClick={() => send(null)}>
          <Trash2 size={18} /> It did not happen
        </button>
      </div>
    </Modal>
  )
}

function LinkDialog({ table, close }: { table: Key; close: () => void }) {
  const [copied, setCopied] = useState(false)
  const link = `${location.origin}/table#${table.id}.${table.token}`
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
  return (
    <Modal title="Open on another device" close={close}>
      <div className="grid gap-4">
        {local ? (
          <p>
            This page only opens on this computer. To use a phone at the table,
            start Tidehold for your home network as described in
            docs/table_mode.md, then open that address and come back here.
          </p>
        ) : (
          <>
            <p>Whoever has this link can see and change this table.</p>
            <input
              className="entry"
              readOnly
              value={link}
              aria-label="Link to this table"
              onFocus={(e) => e.target.select()}
            />
            <button
              className="primary"
              onClick={() =>
                navigator.clipboard?.writeText(link).then(() => setCopied(true))
              }
            >
              {copied ? 'Copied' : 'Copy the link'}
            </button>
          </>
        )}
      </div>
    </Modal>
  )
}

function Sensors({
  table,
  shot: s,
  ready,
  setError,
  dialog,
  close,
}: {
  table: Key
  shot: Shot
  ready: Ready | null
  setError: (e: string) => void
  dialog: boolean
  close: () => void
}) {
  const [camera, setCamera] = useState<Sensor>()
  const [mic, setMic] = useState<Sensor>()
  const [look, setLook] = useState<Look & { error?: string }>()
  const [words, setWords] = useState('')
  const [speaker, setSpeaker] = useState<number | null>(null)
  const [agreed, setAgreed] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const running = useRef<Sensor[]>([])
  running.current = [camera, mic].filter((x) => x !== undefined)
  useEffect(() => () => running.current.forEach((x) => x.stop()), [])
  const secure = window.isSecureContext && !!navigator.mediaDevices

  async function start(kind: 'camera' | 'mic') {
    try {
      if (kind === 'camera')
        setCamera(
          await startCamera(
            table,
            video.current!,
            (l) => (setLook(l), l.error && setError(l.error)),
            () => (setCamera(undefined), setLook(undefined)),
          ),
        )
      else
        setMic(
          await startMicrophone(
            table,
            (n) => {
              if (n.error) setError(n.error)
              if (n.text) setWords(n.text)
            },
            () => setMic(undefined),
          ),
        )
      close()
    } catch (e) {
      setError((e as Error).message)
      close()
    }
  }
  const on = s.live.camera || s.live.voice
  return (
    <>
      {on && (
        <div className="on-air" role="status">
          <i aria-hidden="true" />
          {[s.live.camera && 'Camera', s.live.voice && 'Microphone']
            .filter(Boolean)
            .join(' and ')}{' '}
          on
          {s.keep_media && ', saving'}
          {camera && (
            <button onClick={camera.stop}>
              <Camera size={16} /> Turn off
            </button>
          )}
          {mic && (
            <button onClick={mic.stop}>
              <Mic size={16} /> Turn off
            </button>
          )}
        </div>
      )}
      <div className="camera-view panel" hidden={!camera}>
        <div>
          <video ref={video} muted playsInline aria-label="Camera picture" />
          {look?.outline && (
            <svg
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <polygon
                points={look.outline.map((p) => p.join(',')).join(' ')}
              />
            </svg>
          )}
        </div>
        <p role="status">
          {!look
            ? 'Looking for the island…'
            : !look.found
              ? 'I cannot see the whole island. Move the camera back or higher.'
              : look.covered > 0.3
                ? 'Part of the island is covered.'
                : 'I see the island' +
                  (look.dice.length === 2
                    ? ` and dice showing ${look.dice[0][0] + look.dice[1][0]}`
                    : '') +
                  '.'}
        </p>
        {look?.missing && look.missing.length > 0 && (
          <p className="check">
            In the log but not on the table: {look.missing.join(', ')}. Correct
            the log if that is wrong.
          </p>
        )}
      </div>
      {mic && (
        <div className="panel who" role="group" aria-label="Who is speaking">
          <span>
            <Mic size={16} /> {words ? `“${words}”` : 'Listening'}
          </span>
          <button
            aria-pressed={speaker === null}
            onClick={() => (setSpeaker(null), mic.send({ speaker: null }))}
          >
            Whose turn it is
          </button>
          {s.players.map((p, i) => (
            <button
              key={i}
              aria-pressed={speaker === i}
              onClick={() => (setSpeaker(i), mic.send({ speaker: i }))}
            >
              {p}
            </button>
          ))}
        </div>
      )}
      {dialog && (
        <Modal title="Camera and microphone" close={close}>
          <div className="grid gap-4">
            <p>
              Pictures and sound go only to the computer that runs Tidehold and
              are used on the spot. Nothing is saved unless you turn that on
              below.
            </p>
            {!secure && (
              <p className="check">
                This browser allows a live camera and microphone only on a
                secure page. Use them on the computer itself, or set up a secure
                address as described in docs/table_mode.md. Photos of the island
                work without it.
              </p>
            )}
            <label className="mine">
              <input
                type="checkbox"
                checked={agreed}
                onChange={(e) => setAgreed(e.target.checked)}
              />
              Everyone at the table agrees to this
            </label>
            <button
              className="primary"
              disabled={!agreed || !secure || !!camera || !ready?.camera}
              onClick={() => void start('camera')}
            >
              <Camera />{' '}
              {camera
                ? 'The camera is on'
                : ready?.camera
                  ? 'Turn the camera on'
                  : 'The camera reader is not installed'}
            </button>
            <button
              className="primary"
              disabled={!agreed || !secure || !!mic || !ready?.speech}
              onClick={() => void start('mic')}
            >
              <Mic />{' '}
              {mic
                ? 'The microphone is on'
                : ready?.speech
                  ? 'Turn the microphone on'
                  : 'No speech recogniser here'}
            </button>
            {ready?.speech && (
              <small>
                Speech goes through {ready.speech}. It mishears often, so it
                asks before it records.
              </small>
            )}
            <label className="mine">
              <input
                type="checkbox"
                disabled={!agreed && !s.keep_media}
                checked={s.keep_media}
                onChange={(e) =>
                  void call(`/${table.id}/media`, table, {
                    keep: e.target.checked,
                  }).catch((x) => setError(x.message))
                }
              />
              Save photos and recordings on that computer, to measure how well
              this works
            </label>
          </div>
        </Modal>
      )}
    </>
  )
}
