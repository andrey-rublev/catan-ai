import { ResourceIcon } from './ResourceIcon'
import { useContext, useEffect, useLayoutEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  Award,
  Boxes,
  Castle,
  Copy,
  ScrollText,
  ArrowLeftRight,
  Dices,
  House,
  Landmark,
  Layers,
  Pause,
  Play,
  Route,
  SkipForward,
  Undo2,
  UsersRound,
  X,
} from 'lucide-react'
import { usePlayback } from './playback'
import { Settings } from './Preferences'
import { Tutorial, type Guide } from './Tutorial'
import { Coach, useCoach } from './Coach'
import { Handoff } from './GameReview'
import { Analysis, type Open } from './History'
import { Players, Journal, Finish } from './Standings'
import { Board } from './Board'
import { Modal, Question, Announcer } from './Modal'
import { Plenty, Trade, TradeReply, cardName } from './Trade'
import {
  colors,
  dicePips,
  diceValues,
  label,
  names,
  resources,
  type Frame,
  type Move,
  type Session,
  type Setup,
} from './types'

type Send = (data: object) => void
type Act = (move: Move) => void
const cards = ['Knight', 'Road Building', 'Year of Plenty', 'Monopoly', 'Victory point']
const devKinds = ['PLAY_KNIGHT', 'PLAY_ROAD_BUILDING', 'PLAY_YEAR_OF_PLENTY', 'PLAY_MONOPOLY']
const costs = [
  { name: 'Road', kind: 'BUILD_ROAD', icon: Route, cost: [1, 1, 0, 0, 0] },
  {
    name: 'Settlement',
    kind: 'BUILD_SETTLEMENT',
    icon: House,
    cost: [1, 1, 1, 1, 0],
  },
  { name: 'City', kind: 'BUILD_CITY', icon: Castle, cost: [0, 0, 0, 2, 3] },
  { name: 'Dev card', kind: 'BUY_DEV', icon: Layers, cost: [0, 0, 1, 1, 1] },
]
const phaseText: Record<string, string> = {
  SETUP_SETTLEMENT: 'Place a settlement',
  SETUP_ROAD: 'Connect a road',
  PRE_ROLL: 'Roll the dice',
  DISCARD: 'Discard resources',
  ROBBER: 'Move the robber',
  MAIN: 'Build, trade or end turn',
  FREE_ROAD: 'Place a free road',
  OVER: 'Game over',
}

function Invite({ game, s, close }: { game: Session; s: Frame; close: () => void }) {
  const [copied, setCopied] = useState('')
  return (
    <Modal title="Invite friends" close={close}>
      <p>Send each player their own single-use link or code.</p>
      {Object.entries(game.invites).map(([key, i]) => {
        const code = game.id + '-' + key,
          link = location.origin + '/#join=' + code
        return (
          <div key={key} className="my-4 grid gap-2">
            <b>
              {names[s.colors[i]]} · {code}
            </b>
            <input
              className="entry"
              readOnly
              aria-label="Invitation link"
              value={link}
              onFocus={(e) => e.target.select()}
            />
            <button
              className="secondary"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(link)
                  setCopied(key)
                } catch {
                  setCopied('manual')
                }
              }}
            >
              <Copy size={16} />
              {copied === key
                ? 'Copied'
                : copied === 'manual'
                  ? 'Select and copy the link above'
                  : 'Copy link'}
            </button>
          </div>
        )
      })}
    </Modal>
  )
}

export function Table({
  session,
  guide,
  exit,
  again,
  coach,
  dismissCoach,
  open,
}: {
  session: Session
  guide: Guide
  dismissCoach: () => void
  coach: boolean
  open: Open
  exit: () => void
  again: (setup: Setup, sameIsland: boolean) => Promise<void>
}) {
  const prefs = useContext(Settings)
  const setup = session.setup
  const keys = Object.keys(session.tokens),
    local = Object.values(session.tokens)
  const hot = keys.length > 1
  const [token, setToken] = useState(keys[0])
  const [ready, setReady] = useState(!hot)
  const { state, busy, receive, reset } = usePlayback(prefs.motion, token)
  const [status, setStatus] = useState('Connecting…'),
    [error, setError] = useState('')
  const [invite, setInvite] = useState(
    !!Object.keys(session.invites).length && !sessionStorage.getItem(session.id),
  )
  const socket = useRef<WebSocket | null>(null)
  // The position already played on this connection, until the server answers.
  const played = useRef(-1)
  useEffect(() => {
    let disposed = false,
      timer = 0
    function connect() {
      const ws = new WebSocket(
        (location.protocol === 'https:' ? 'wss://' : 'ws://') +
          location.host +
          '/api/games/' +
          session.id,
      )
      reset()
      played.current = -1
      socket.current = ws
      ws.onopen = () => ws.send(JSON.stringify({ token }))
      ws.onmessage = (e) => {
        if (disposed) return
        const frame = JSON.parse(e.data)
        if (frame.error) {
          played.current = -1
          setError(frame.error)
          return
        }
        receive(frame)
        setError('')
        setStatus('')
        if (
          hot &&
          local.includes(frame.current_player) &&
          frame.current_player !== frame.player &&
          !frame.forced &&
          frame.phase !== 'OVER'
        )
          setReady(false)
      }
      ws.onclose = (e) => {
        if (disposed) return
        if (e.code === 4403) {
          setStatus('This game or seat is no longer available.')
          return
        }
        if (hot) setReady(false)
        setStatus('Reconnecting…')
        timer = window.setTimeout(connect, 1300)
      }
    }
    connect()
    return () => {
      disposed = true
      clearTimeout(timer)
      socket.current?.close()
    }
  }, [session, token])
  function send(data: { action?: number; take_back?: true; rev?: number; delay_ms?: number }) {
    if (socket.current?.readyState !== WebSocket.OPEN) return
    if (data.rev !== undefined) {
      // A second quick press would only be refused as out of date.
      if (data.rev === played.current) return
      played.current = data.rev
    }
    socket.current.send(JSON.stringify(data))
  }
  const speed = useRef(prefs.delay)
  useEffect(() => {
    if (speed.current !== prefs.delay && state && !status && !state.scores) {
      speed.current = prefs.delay
      if (!session.guest) send({ delay_ms: prefs.delay })
    }
  }, [prefs.delay, state, status, session])
  if (status || !state)
    return (
      <main className="waiting">
        {status}
        <button className="glass" onClick={exit}>
          Return to lobby
        </button>
      </main>
    )
  const next = state.current_player
  const waiting = hot && (!local.includes(next) || !!state.forced)
  const revealed = !hot || (ready && state.player === next)
  return (
    <>
      <Announcer />
      {revealed || waiting || state.phase === 'OVER' ? (
        <Game
          key={waiting ? 'public' : token}
          guide={guide}
          game={session.id}
          token={token}
          reviewTokens={session.guest || local[0] === null ? undefined : session.tokens}
          coach={coach}
          dismissCoach={dismissCoach}
          open={open}
          s={hot && (waiting || state.scores) ? { ...state, player: null, actions: [] } : state}
          shared={hot}
          busy={busy}
          send={send}
          exit={exit}
          again={setup && ((sameIsland) => again(setup, sameIsland))}
          invite={Object.keys(session.invites).length ? () => setInvite(true) : undefined}
        />
      ) : (
        <main className="waiting" key={next}>
          <Handoff
            seat={next}
            color={state.colors[next]}
            show={() => {
              if (next !== state.player) {
                reset()
                setStatus('Switching seats…')
                setToken(keys[local.indexOf(next)])
              }
              setReady(true)
            }}
          />
        </main>
      )}
      {error && (
        <button className="notice" role="alert" onClick={() => setError('')}>
          {error}
        </button>
      )}
      {invite && (
        <Invite
          s={state}
          game={session}
          close={() => {
            sessionStorage.setItem(session.id, 'shown')
            setInvite(false)
          }}
        />
      )}
    </>
  )
}

function Stock({ values }: { values: number[] }) {
  return (
    <span className="stock" role="list">
      {resources.map((name, i) => (
        <span key={name} role="listitem">
          <b className={'resource r' + i}>
            <span aria-hidden="true">
              <ResourceSymbol id={i} />
            </span>
            {values[i]}
          </b>
          {name}
        </span>
      ))}
    </span>
  )
}

function ResourceSymbol({ id }: { id: number }) {
  return (
    <span className={'symbol r' + id} role="img" title={resources[id]} aria-label={resources[id]}>
      <ResourceIcon id={id} />
    </span>
  )
}

function Die({ value }: { value: number }) {
  return (
    <span aria-hidden="true">
      <svg width="30" height="30" viewBox="0 0 30 30">
        <rect width="30" height="30" rx="6" fill="#fff6db" />
        {dicePips[value - 1].map((i) => (
          <circle
            key={i}
            cx={7 + (i % 3) * 8}
            cy={7 + Math.floor(i / 3) * 8}
            r="2.55"
            fill="#183548"
          />
        ))}
      </svg>
    </span>
  )
}

function Roll({ s }: { s: Frame }) {
  if (!s.roll) return null
  const { rev, total, gains } = s.roll
  const [a, b] = diceValues(s.roll)
  return (
    <div className="roll" key={rev}>
      <div className="dice" role="img" aria-label={'Last roll ' + total}>
        <Die value={a} />
        <Die value={b} />
      </div>
      <strong>{total}</strong>
      <div className="gains" role="group" aria-label="Cards gained">
        {gains.map((n, i) => (
          <span
            role="img"
            key={i}
            data-gain={i}
            title={label(s, i) + ' gained ' + n}
            aria-label={label(s, i) + ' gained ' + n}
          >
            <i
              style={{
                borderColor: colors[s.colors[i]],
                background: 'color-mix(in srgb, ' + colors[s.colors[i]] + ' 22%, transparent)',
                color: '#fff',
              }}
            >
              {i === s.player ? 'Y' : names[s.colors[i]][0]}
            </i>
            +{n}
          </span>
        ))}
      </div>
    </div>
  )
}

function Playback({ s, send }: { s: Frame; send: Send }) {
  return (
    <section className="panel playback grid gap-3">
      <h3>Playback</h3>
      <div className="flex gap-2">
        <button className="primary" onClick={() => send({ control: s.paused ? 'play' : 'pause' })}>
          {s.paused ? (
            <>
              <Play />
              Play
            </>
          ) : (
            <>
              <Pause />
              Pause
            </>
          )}
        </button>
        <button
          className="secondary"
          disabled={!s.paused}
          onClick={() => send({ control: 'step' })}
        >
          <SkipForward size={18} />
          Step
        </button>
      </div>
      <label>
        Speed · {(s.delay_ms / 1000).toFixed(2)}s per move
        <input
          className="w-full"
          type="range"
          min="0"
          max="2500"
          step="50"
          value={2500 - s.delay_ms}
          onChange={(e) => send({ delay_ms: 2500 - Number(e.target.value) })}
        />
      </label>
    </section>
  )
}

function Choices({
  s,
  moves,
  act,
  close,
}: {
  s: Frame
  moves: Move[]
  act: Act
  close?: () => void
}) {
  const kind = moves[0].kind
  const title =
    kind === 'DISCARD'
      ? 'Discard · ' + s.pending_discards[s.current_player] + ' left'
      : kind === 'MOVE_ROBBER'
        ? 'Choose who to steal from'
        : cards[devKinds.indexOf(kind)]
  return (
    <Question title={title} close={close}>
      <div className="question-actions">
        {moves.map((m) => (
          <button
            className="secondary capitalize"
            key={m.id}
            aria-label={kind === 'MOVE_ROBBER' ? undefined : m.label}
            onClick={() => act(m)}
          >
            {kind === 'MOVE_ROBBER' ? label(s, m.b) : m.label.replace(/^(Discard|Monopoly) /, '')}
          </button>
        ))}
      </div>
    </Question>
  )
}

function Bank({ s }: { s: Frame }) {
  return (
    <section className="panel bank">
      <h3>
        <Landmark />
        Bank <small>{s.deck_size} dev cards</small>
      </h3>
      <Stock values={s.bank} />
    </section>
  )
}

function Turn({
  s,
  kind,
  cancel,
  takeBack,
  summary,
}: {
  s: Frame
  kind: string
  cancel: () => void
  takeBack?: () => void
  summary: () => void
}) {
  const actor = s.current_player
  const current = s.player === actor
  const thinking = s.seats[actor] !== 'human' && !s.paused
  const round = s.setup_index < s.seats.length ? 1 : 2
  const step = s.turn ? 'Turn ' + s.turn : 'Setup ' + round + ' of 2'
  const prompt = kind
    ? 'Choose a ' + kind.split('_')[1].toLowerCase() + ' site'
    : phaseText[s.phase]
  const hints: Record<string, string> = {
    SETUP_SETTLEMENT:
      round === 1
        ? 'Pick a marked corner next to productive tiles.'
        : 'Collect starting cards from adjacent tiles.',
    SETUP_ROAD: 'Choose a highlighted edge beside your settlement.',
    PRE_ROLL: 'Roll to collect resources from matching tiles.',
    ROBBER: 'Choose a highlighted tile to block production.',
    FREE_ROAD:
      s.free_roads +
      ' free road' +
      (s.free_roads === 1 ? '' : 's') +
      ' left. Choose a highlighted edge.',
    MAIN: kind
      ? 'Choose a highlighted spot on the island.'
      : 'Choose an available action or finish your turn.',
  }
  const name = label(s, actor)
  const outcome =
    s.trade_result &&
    {
      DECLINE: 'No one accepted the offer.',
      CANCEL: 'Offer withdrawn.',
      CONFIRM: 'Trade complete. Hands updated.',
    }[s.trade_result]
  const phase = s.phase.startsWith('SETUP')
    ? s.phase === 'SETUP_ROAD'
      ? 'Road placement'
      : 'Settlement placement'
    : (
        {
          MAIN: 'Building and trading',
          PRE_ROLL: 'Dice roll',
          ROBBER: 'Robber move',
          DISCARD: 'Discarding cards',
          FREE_ROAD: 'Free road placement',
        } as Record<string, string>
      )[s.phase]
  return (
    <div className="turn" role="status" aria-live="off" tabIndex={-1}>
      {s.scores ? (
        <button className="glass" onClick={summary}>
          View game recap
        </button>
      ) : (
        <>
          <div className="turn-line">
            <span>
              <i className="dot" style={{ background: colors[s.colors[actor]] }} />
              {step} · {current ? 'Your turn' : name}
            </span>
            <strong>
              {s.offer
                ? actor === s.turn_player
                  ? 'Choosing a partner'
                  : 'Reviewing an offer'
                : current
                  ? prompt
                  : s.paused
                    ? 'Playback paused'
                    : thinking
                      ? 'Thinking…'
                      : 'Waiting for player'}
            </strong>
            {kind && <button onClick={cancel}>Cancel</button>}
          </div>
          <p>
            {takeBack && !kind ? (
              <>
                {s.phase === 'FREE_ROAD' && s.free_roads + ' left · '}
                <button
                  className="take-back"
                  onClick={takeBack}
                  aria-keyshortcuts="Control+Z Meta+Z"
                >
                  <Undo2 size={15} aria-hidden="true" /> Take back your last move
                </button>
              </>
            ) : s.offer ? (
              `${label(s, s.turn_player)} · ${cardName(s.offer.a)} for ${cardName(s.offer.b)}`
            ) : outcome && !kind ? (
              outcome
            ) : current ? (
              hints[s.phase]
            ) : (
              phase
            )}
          </p>
        </>
      )}
    </div>
  )
}

export function Game({
  puzzle,
  game = '',
  guide,
  shared = false,
  busy = false,
  token = '',
  reviewTokens,
  coach = false,
  dismissCoach,
  open,
  s,
  send,
  exit,
  again,
  invite,
}: {
  puzzle?: {
    heading: React.ReactNode
    footer: React.ReactNode
    reveal?: React.ReactNode
    best?: Move
  }
  s: Frame
  send: Send
  exit: () => void
  again?: (sameIsland: boolean) => Promise<void>
  invite?: () => void
  game?: string
  guide?: Guide
  shared?: boolean
  /** The last move is still being shown, so don't cover it with a question. */
  busy?: boolean
  token?: string
  reviewTokens?: Session['tokens']
  dismissCoach?: () => void
  coach?: boolean
  open?: Open
}) {
  const prefs = useContext(Settings)
  const [confirmRev, setConfirmRev] = useState<number>()
  const [kind, setKind] = useState(''),
    [choices, setChoices] = useState<Move[]>([])
  const current = s.player === s.current_player,
    watch = s.player === null
  const active = coach && current && !s.scores && !s.forced
  const advice = useCoach(game, token, s.rev, active)
  const [pick, setPick] = useState({ rev: -1, i: 0 })
  const selected = pick.rev === s.rev ? pick.i : 0
  const tips = active ? (
    <Coach
      advice={advice?.result}
      selected={selected}
      message={advice && !advice.result ? 'Coach unavailable. You can keep playing.' : undefined}
      select={(i) => {
        setPick({ rev: s.rev, i })
        const action = advice?.result?.candidates[i]
        if (s.phase === 'MAIN' && action?.kind.startsWith('BUILD_')) setKind(action.kind)
      }}
    />
  ) : null
  const find = (k: string) => s.actions.filter((m) => m.kind === k)
  const act: Act = (m) => {
    setPanel('')
    if (guide?.active) {
      if (guide.step === 0 && s.phase === 'SETUP_SETTLEMENT') guide.show(1)
      else if (guide.step === 1 && s.phase === 'SETUP_ROAD') guide.show(2)
      else if (guide.step === 2 && m.kind === 'ROLL') guide.show(3)
      else if (guide.step === 3 && m.kind.startsWith('BUILD_')) guide.show(4)
    }
    send({ action: m.id, rev: s.rev })
    setKind('')
    setChoices([])
  }
  const choose = (moves: Move[]) => {
    if (moves[0].kind === 'MOVE_ROBBER' && moves[0].b >= 0) ask({ choices: moves })
    else act(moves[0])
  }
  const [panel, setPanel] = useState('')
  const [tradeRev, setTradeRev] = useState<number>()
  const [showSummary, setShowSummary] = useState(true)
  const asked = current && !busy && ((!!s.offer && !s.forced) || s.phase === 'DISCARD')
  // The game waits for this answer, so don't leave it behind an open list.
  useEffect(() => {
    if (asked) setPanel('')
  }, [asked])
  /** Only one of these is open at a time. */
  const ask = (next: { trade?: boolean; end?: boolean; choices?: Move[] } = {}) => {
    setKind('')
    setTradeRev(next.trade ? s.rev : undefined)
    setConfirmRev(next.end ? s.rev : undefined)
    setChoices(next.choices ?? [])
  }
  const main = useRef<HTMLElement>(null)
  const placements = s.phase === 'MAIN' ? find(kind) : s.actions
  const cancel = () => {
    setKind('')
    const cost = main.current?.querySelector<HTMLButtonElement>('.cost[aria-pressed="true"]')
    if (cost?.offsetWidth) cost.focus()
    else main.current?.querySelector<HTMLButtonElement>('.show-builds')?.focus()
  }
  const takeBack =
    current && s.can_take_back && !s.offer && !s.scores
      ? () => {
          setPanel('')
          setKind('')
          setChoices([])
          send({ take_back: true, rev: s.rev })
        }
      : undefined
  useEffect(() => {
    if (!takeBack) return
    const undo = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.shiftKey || e.altKey || e.key.toLowerCase() !== 'z') return
      if (
        document.querySelector('dialog[open]') ||
        (e.target as Element).closest?.('input, textarea')
      )
        return
      e.preventDefault()
      takeBack()
    }
    document.addEventListener('keydown', undo)
    return () => document.removeEventListener('keydown', undo)
  })
  // A disabled/removed action releases focus. Park it on the prompt while
  // bots play, without interrupting a reader exploring other controls.
  useLayoutEffect(() => {
    if (puzzle && !kind) return
    const modal = document.querySelector('dialog:modal') ?? document.querySelector('dialog[open]')
    const focus = document.activeElement
    if (modal) {
      if (focus === document.body) modal.querySelector<HTMLElement>('button:enabled')?.focus()
      return
    }
    const root = main.current!
    const prompt = root.querySelector<HTMLElement>('.turn')!
    const board = root.querySelector<SVGGElement>('.target[tabindex="0"]')
    if (
      !kind &&
      focus !== document.body &&
      focus !== prompt &&
      !focus?.matches(':disabled, .target, .island [role=img]')
    )
      return
    const action = root.querySelector<HTMLButtonElement>(
      '.hand .primary:enabled, .playback .primary',
    )
    const next = board ?? action ?? prompt
    if (focus !== next) next.focus({ preventScroll: true })
  }, [current, s.phase, kind, s.rev, panel, active])
  const builds = (
    <section className="panel builds">
      <h3>
        <House />
        Build costs
      </h3>
      {costs.map(({ name, kind: k, icon: Icon, cost }) => {
        const available = s.phase === 'MAIN' && find(k).length > 0
        const price = cost.flatMap((n, i) => (n ? [n + ' ' + resources[i]] : [])).join(', ')
        return (
          <button
            key={k}
            className="cost"
            aria-description={price}
            title={price}
            aria-pressed={k === 'BUY_DEV' ? undefined : kind === k}
            disabled={!available}
            onClick={() => {
              setPanel('')
              ask()
              if (k === 'BUY_DEV') act(find(k)[0])
              else setKind(kind === k ? '' : k)
            }}
          >
            <span>
              <Icon size={16} />
              {name}
            </span>
            <span className="price" aria-hidden="true">
              {cost.map(
                (n, i) =>
                  n > 0 && (
                    <span key={i} className={'ingredient r' + i}>
                      {n > 1 && n}
                      <ResourceSymbol id={i} />
                    </span>
                  ),
              )}
            </span>
          </button>
        )
      })}
    </section>
  )
  const development = !watch && (
    <section className="panel development">
      <h3>
        <Award />
        Development{' '}
        <small>
          {s.dev_counts[s.player!] || 'No'} {s.dev_counts[s.player!] === 1 ? 'card' : 'cards'}
        </small>
      </h3>
      {cards.map((name, i) => {
        const options = find(devKinds[i])
        return (
          s.dev_cards[i] > 0 && (
            <button
              key={i}
              className="card"
              disabled={!options.length}
              onClick={() => {
                setPanel('')
                if (i >= 2) ask({ choices: options })
                else act(options[0])
              }}
            >
              {name} × {s.dev_cards[i]}{' '}
              <b>{options.length ? 'Play' : i === 4 ? '+ VP' : 'Unavailable'}</b>
            </button>
          )
        )
      })}
    </section>
  )
  const hand = !watch && (
    <>
      <h3>
        <Boxes />
        {panel === 'My hand' ? 'Resources' : 'My hand'}{' '}
        <small>
          {s.my_vp} VP · {s.resource_counts[s.player!]}{' '}
          {s.resource_counts[s.player!] === 1 ? 'resource' : 'resources'}
        </small>
      </h3>
      <Stock values={s.resources} />
    </>
  )
  const menu = [
    { title: 'Players', icon: UsersRound, content: <Players s={s} /> },
    ...(puzzle?.reveal ? [{ title: 'My hand', icon: Boxes, content: hand }] : []),
    ...(puzzle ? [] : [{ title: 'Game log', icon: ScrollText, content: <Journal s={s} /> }]),
    { title: 'Bank', icon: Landmark, content: <Bank s={s} /> },
  ]
  const question = asked ? (
    s.offer ? (
      <TradeReply key={s.rev} s={s} offer={s.offer} act={act} />
    ) : (
      <Choices key={s.rev} s={s} moves={s.actions} act={act} />
    )
  ) : choices[0]?.kind === 'PLAY_YEAR_OF_PLENTY' ? (
    <Plenty moves={choices} act={act} close={() => setChoices([])} />
  ) : choices.length ? (
    <Choices s={s} moves={choices} act={act} close={() => setChoices([])} />
  ) : confirmRev === s.rev ? (
    <Question
      title="End this turn?"
      note={`You keep your ${s.resource_counts[s.player!]} unspent resource ${
        s.resource_counts[s.player!] === 1 ? 'card' : 'cards'
      } for later turns.`}
      close={() => setConfirmRev(undefined)}
    >
      <div className="question-actions">
        <button className="secondary" onClick={() => setConfirmRev(undefined)}>
          Keep playing
        </button>
        <button
          className="primary"
          onClick={() => {
            setConfirmRev(undefined)
            act(find('END_TURN')[0])
          }}
        >
          End turn
        </button>
      </div>
    </Question>
  ) : tradeRev === s.rev ? (
    <Trade
      s={s}
      close={() => setTradeRev(undefined)}
      act={(m) => {
        setTradeRev(undefined)
        act(m)
      }}
    />
  ) : null
  return (
    <main
      className={
        'game' +
        (puzzle ? ' puzzle' : '') +
        (active && s.phase.startsWith('SETUP') ? ' coached-setup' : '')
      }
      data-rev={s.rev}
      data-lesson={!watch && !s.scores ? guide?.target : undefined}
      ref={main}
      onKeyDown={(e) => {
        if (e.key === 'Escape' && kind && !(e.target as Element).closest('dialog')) cancel()
      }}
    >
      <section className="playfield" aria-label="Game board">
        {puzzle ? (
          <div className="turn">
            {puzzle.heading}
            {kind && (
              <p>
                Choose a {kind.slice(6).toLowerCase()} site ·{' '}
                <button onClick={cancel}>Cancel</button>
              </p>
            )}
          </div>
        ) : (
          <Turn
            s={s}
            kind={kind}
            cancel={cancel}
            takeBack={takeBack}
            summary={() => setShowSummary(true)}
          />
        )}
        {question}
        {!watch && !s.scores && guide?.active && <Tutorial guide={guide} s={s} />}
        <Board
          lesson={!watch && !s.scores ? guide?.target : undefined}
          board={s.board}
          state={s}
          moves={placements}
          key={puzzle?.reveal ? 'answer' : 'board'}
          hints={puzzle?.best ? [puzzle.best] : advice?.result?.candidates}
          selected={selected}
          choose={choose}
        />
        {puzzle ? (
          puzzle.footer
        ) : (
          <div className="result">
            {s.roll ? (
              <Roll s={s} />
            ) : (
              <span>
                {s.turn ? 'Waiting for the first roll' : 'More dots on a tile mean better odds.'}
              </span>
            )}
          </div>
        )}
      </section>
      <nav className="quick" aria-label="Table details">
        {puzzle?.reveal && (
          <button className="puzzle-back" onClick={exit}>
            All puzzles
          </button>
        )}
        {menu.map(({ title, icon: Icon }) => (
          <button key={title} data-panel={title} onClick={() => setPanel(title)}>
            <Icon />
            {puzzle?.reveal && title === 'My hand' ? 'Hand' : title}
          </button>
        ))}
        {invite && <button onClick={invite}>Invites</button>}
      </nav>
      <aside className="right" aria-label="Game controls">
        {tips && (
          <div
            className="advice-sheet"
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.stopPropagation()
                dismissCoach?.()
              }
            }}
          >
            <button className="dismiss-coach icon" onClick={dismissCoach} aria-label="Close coach">
              <X size={18} />
            </button>
            {tips}
          </div>
        )}
        {puzzle?.reveal ?? (
          <>
            {watch ? (
              !s.scores &&
              (shared ? (
                <p className="panel">Local hands are hidden.</p>
              ) : (
                <Playback s={s} send={send} />
              ))
            ) : (
              <section className="panel hand" aria-label="Turn actions">
                <div className="hand-details">{hand}</div>
                <button
                  className="show-hand"
                  onClick={() => setPanel('My hand')}
                  aria-haspopup="dialog"
                >
                  <Boxes size={18} />{' '}
                  <span>
                    <span className="sr-only">My </span>Hand
                  </span>
                  <span className="hand-counts" aria-hidden="true">
                    <Stock values={s.resources} />
                  </span>
                </button>
                <div className="actions">
                  <button
                    className="secondary show-builds"
                    aria-haspopup="dialog"
                    onClick={() => setPanel('Build')}
                  >
                    <House size={17} /> Build
                  </button>
                  {find('ROLL').map((m) => (
                    <button className="primary" key={m.id} onClick={() => act(m)}>
                      <Dices />
                      Roll dice
                    </button>
                  ))}
                  {!find('ROLL').length && (
                    <>
                      <button
                        className="secondary"
                        disabled={!find('TRADE').length && !find('OFFER').length}
                        aria-expanded={tradeRev === s.rev}
                        onClick={() => ask({ trade: tradeRev !== s.rev })}
                      >
                        <ArrowLeftRight size={16} />
                        Trade
                      </button>
                      <button
                        className="primary"
                        disabled={!find('END_TURN').length}
                        onClick={() =>
                          !puzzle && prefs.confirm && s.resource_counts[s.player!] > 0
                            ? ask({ end: true })
                            : act(find('END_TURN')[0])
                        }
                      >
                        End turn <ArrowRight />
                      </button>
                    </>
                  )}
                </div>
              </section>
            )}
            {panel !== 'Build' && builds}
            {panel !== 'My hand' && development}
          </>
        )}
        {active ? (
          <button className="glass open-bank" onClick={() => setPanel('Bank')}>
            <Landmark size={16} />
            Bank
          </button>
        ) : (
          <Bank s={s} />
        )}
      </aside>
      <aside className="left" aria-label="Standings and activity">
        <Players s={s} />
        {invite && (
          <button className="glass" onClick={invite}>
            Invitations
          </button>
        )}
        {puzzle?.reveal ? (
          <section className="panel">{hand}</section>
        ) : (
          !puzzle && <Journal s={s} />
        )}
      </aside>
      {panel && (!s.scores || puzzle) && (
        <Modal title={panel} close={() => setPanel('')}>
          {panel === 'Build' ? (
            builds
          ) : panel === 'My hand' ? (
            <>
              {hand}
              {development}
            </>
          ) : (
            menu.find((item) => item.title === panel)?.content
          )}
        </Modal>
      )}
      {open && s.scores && showSummary && (
        <Finish
          s={s}
          exit={exit}
          again={again}
          close={() => {
            setShowSummary(false)
            requestAnimationFrame(() =>
              main.current?.querySelector<HTMLButtonElement>('.turn button')?.focus(),
            )
          }}
        >
          <Analysis tokens={reviewTokens} game={game} open={open} s={s} />
        </Finish>
      )}
    </main>
  )
}
