import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  Award,
  Boxes,
  BrickWall,
  Castle,
  Copy,
  Crown,
  Dices,
  House,
  Landmark,
  Layers,
  Mountain,
  Pause,
  Play,
  Route,
  Shield,
  SkipForward,
  TreePine,
  UsersRound,
  Wheat,
} from 'lucide-react'
import { Board } from './Board'
import { Modal } from './Modal'
import { colors, label, levels, names, resources, type Frame, type Move, type Session } from './types'

type Send = (data: object) => void
type Act = (move: Move) => void
const cards = ['Knight', 'Road Building', 'Year of Plenty', 'Monopoly', 'Victory point']
const devKinds = ['PLAY_KNIGHT', 'PLAY_ROAD_BUILDING', 'PLAY_YEAR_OF_PLENTY', 'PLAY_MONOPOLY']
const costs = [
  { name: 'Road', kind: 'BUILD_ROAD', icon: Route, cost: [1, 1, 0, 0, 0] },
  { name: 'Settlement', kind: 'BUILD_SETTLEMENT', icon: House, cost: [1, 1, 1, 1, 0] },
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

export function Table({ session, exit }: { session: Session; exit: () => void }) {
  const keys = Object.keys(session.tokens),
    local = Object.values(session.tokens)
  const hot = keys.length > 1
  const [token, setToken] = useState(keys[0])
  const [ready, setReady] = useState(!hot)
  const [state, setState] = useState<Frame>()
  const [status, setStatus] = useState('Connecting…'),
    [error, setError] = useState('')
  const [invite, setInvite] = useState(
    !!Object.keys(session.invites).length && !sessionStorage.getItem(session.id),
  )
  const socket = useRef<WebSocket | null>(null)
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
      socket.current = ws
      ws.onopen = () => ws.send(JSON.stringify({ token }))
      ws.onmessage = (e) => {
        if (disposed) return
        const frame = JSON.parse(e.data)
        if (frame.error) {
          setError(frame.error)
          return
        }
        setState(frame)
        setError('')
        setStatus('')
        if (
          hot &&
          local.includes(frame.current_player) &&
          frame.current_player !== frame.player &&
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
  function send(data: object) {
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(data))
  }
  if (status || !state)
    return (
      <main className="waiting">
        {status}
        <button className="glass" onClick={exit}>
          Return to lobby
        </button>
      </main>
    )
  const next = local.includes(state.current_player) ? state.current_player : state.player!
  return (
    <>
      {ready || state.phase === 'OVER' ? (
        <Game
          key={token}
          s={state}
          send={send}
          exit={exit}
          invite={Object.keys(session.invites).length ? () => setInvite(true) : undefined}
        />
      ) : (
        <main className="waiting">
          <div className="paper grid gap-4">
            <h2>Pass to {names[state.colors[next]]}</h2>
            <p>Only {names[state.colors[next]]} should see this hand.</p>
            <button
              className="primary"
              onClick={() => {
                if (next !== state.player) {
                  setState(undefined)
                  setStatus('Switching seats…')
                  setToken(keys[local.indexOf(next)])
                }
                setReady(true)
              }}
            >
              Show my hand <ArrowRight />
            </button>
          </div>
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

function Players({ s }: { s: Frame }) {
  return (
    <section className="panel roster">
      <h3>
        <UsersRound />
        Players
      </h3>
      {s.seats.map((role, i) => (
        <div key={i} className={'player ' + (s.current_player === i ? 'active' : '')}>
          <div className="flex items-center gap-2">
            <span className="dot" style={{ background: colors[s.colors[i]] }} />
            <b>{label(s, i)}</b>
            <strong className="ml-auto">{s.player === i ? s.my_vp : s.visible_vp[i]} VP</strong>
          </div>
          <div className="stats">
            <span title="Resource cards" aria-label={s.resource_counts[i] + ' resources'}>
              <Boxes />
              {s.resource_counts[i]}
            </span>
            <span title="Development cards" aria-label={s.dev_counts[i] + ' development cards'}>
              <Layers />
              {s.dev_counts[i]}
            </span>
            <span title="Road length" aria-label={'Road length ' + s.road_lengths[i]}>
              <Route />
              {s.road_lengths[i]}
            </span>
            <span title="Knights played" aria-label={s.knights[i] + ' knights'}>
              <Shield />
              {s.knights[i]}
            </span>
          </div>
          <div className="flex gap-2 flex-wrap text-xs">
            {role !== 'human' && (
              <span>
                {levels[role]}
                {role !== s.requested[i] ? ' · fallback' : ''}
              </span>
            )}
            {s.longest_road === i && <b>★ Longest road</b>}
            {s.largest_army === i && <b>★ Largest army</b>}
          </div>
        </div>
      ))}
      <small>10 VP to win</small>
    </section>
  )
}

function Stock({ values }: { values: number[] }) {
  return (
    <div className="stock">
      {resources.map((name, i) => (
        <span key={name}>
          <b className={'resource r' + i}>{values[i]}</b>
          {name}
        </span>
      ))}
    </div>
  )
}

function ResourceSymbol({ id }: { id: number }) {
  const Icon = [TreePine, BrickWall, null, Wheat, Mountain][id]
  return (
    <span className={'resource r' + id} role="img" title={resources[id]} aria-label={resources[id]}>
      {Icon ? (
        <Icon size={14} strokeWidth={2.5} />
      ) : (
        <svg
          width="14"
          height="14"
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
        >
          <path d="M4 11v3m6-3v3M3 11Q0 8 3 6q0-4 4-3 3-2 5 2l2 1v3h-3q0 3-8 2Z" />
        </svg>
      )}
    </span>
  )
}

function Die({ value }: { value: number }) {
  const pips = [[4], [0, 8], [0, 4, 8], [0, 2, 6, 8], [0, 2, 4, 6, 8], [0, 2, 3, 5, 6, 8]]
  return (
    <span aria-hidden="true">
      <svg width="30" height="30" viewBox="0 0 30 30">
        <rect width="30" height="30" rx="6" fill="#fff6db" />
        {pips[value - 1].map((i) => (
          <circle key={i} cx={7 + (i % 3) * 8} cy={7 + Math.floor(i / 3) * 8} r="2.55" fill="#183548" />
        ))}
      </svg>
    </span>
  )
}

function Roll({ s }: { s: Frame }) {
  if (!s.roll) return null
  const { rev, total, gains } = s.roll
  const lo = Math.max(total - 6, 1),
    a = lo + (rev % (Math.min(6, total - 1) - lo + 1))
  return (
    <div className="roll" key={rev} aria-live="polite">
      <div className="dice" role="img" aria-label={'Rolled ' + total}>
        <Die value={a} />
        <Die value={total - a} />
      </div>
      <div className="flex flex-wrap gap-2" aria-label="Cards gained">
        {gains.map((n, i) => (
          <span key={i} title={label(s, i) + ' gained ' + n} aria-label={label(s, i) + ' gained ' + n}>
            <i style={{ background: colors[s.colors[i]] }} />+{n}
          </span>
        ))}
      </div>
    </div>
  )
}

function Finish({ s, exit }: { s: Frame; exit: () => void }) {
  return (
    <Modal
      title={
        s.winner === null ? 'Draw' : s.winner === s.player ? 'You won!' : label(s, s.winner) + ' wins!'
      }
    >
      <div className="grid gap-4">
        {s.scores?.map((points, i) => {
          const buildings = s.buildings.filter((_, v) => s.owners[v] === i)
          return (
            <div key={i}>
              <h3>
                {i === s.winner && <Crown />}
                {label(s, i)} · {points} VP
              </h3>
              <p>
                Settlements {buildings.filter((n) => n === 1).length} · Cities{' '}
                {2 * buildings.filter((n) => n === 2).length} · Cards {points - s.visible_vp[i]}
                {s.longest_road === i ? ' · Longest road 2' : ''}
                {s.largest_army === i ? ' · Largest army 2' : ''}
              </p>
            </div>
          )
        })}
        <button className="primary" onClick={exit}>
          Play again <ArrowRight />
        </button>
      </div>
    </Modal>
  )
}

function Playback({ s, send }: { s: Frame; send: Send }) {
  return (
    <section className="panel grid gap-3">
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
        <button className="secondary" disabled={!s.paused} onClick={() => send({ control: 'step' })}>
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

function Choices({ s, moves, act, close }: { s: Frame; moves: Move[]; act: Act; close?: () => void }) {
  const kind = moves[0].kind
  const title =
    kind === 'DISCARD'
      ? 'Discard · ' + s.pending_discards[s.current_player] + ' left'
      : kind === 'MOVE_ROBBER'
        ? 'Choose who to steal from'
        : kind === 'TRADE'
          ? 'Maritime trade'
          : cards[devKinds.indexOf(kind)]
  return (
    <Modal title={title} close={close}>
      <div className="grid gap-2">
        {kind === 'DISCARD' && <Stock values={s.resources} />}
        {moves.map((m) => (
          <button className="secondary" key={m.id} onClick={() => act(m)}>
            {kind === 'MOVE_ROBBER' ? label(s, m.b) : m.label}
          </button>
        ))}
      </div>
    </Modal>
  )
}

function Game({
  s,
  send,
  exit,
  invite,
}: {
  s: Frame
  send: Send
  exit: () => void
  invite?: () => void
}) {
  const [kind, setKind] = useState(''),
    [choices, setChoices] = useState<Move[]>([])
  const current = s.player === s.current_player,
    watch = s.player === null
  const find = (k: string) => s.actions.filter((m) => m.kind === k)
  const act: Act = (m) => {
    send({ action: m.id, rev: s.rev })
    setKind('')
    setChoices([])
  }
  const choose = (moves: Move[]) => {
    if (moves[0].kind === 'MOVE_ROBBER' && moves[0].b >= 0) setChoices(moves)
    else act(moves[0])
  }
  const prompt = kind ? 'Choose a ' + kind.split('_')[1].toLowerCase() + ' site' : phaseText[s.phase]
  return (
    <main className="game">
      <aside className="left">
        <Players s={s} />
        {invite && (
          <button className="glass" onClick={invite}>
            Invitations
          </button>
        )}
        <section className="panel journal">
          <h3>Game log</h3>
          <ol aria-live="polite">
            {s.log.length === 0 && <li>Island ready. Setup begins.</li>}
            {s.log
              .slice()
              .reverse()
              .map(([i, text], j) => (
                <li key={s.rev - j}>
                  <b>{label(s, i)}</b> {text}
                </li>
              ))}
          </ol>
        </section>
      </aside>
      <section className="playfield">
        <div className="turn" role="status">
          <i className="dot" style={{ background: colors[s.colors[s.current_player]] }} />
          <span>
            {s.turn ? 'Turn ' + s.turn : 'Setup'} · {current ? 'Your turn' : label(s, s.current_player)}
          </span>
          <strong>
            {prompt}
            {s.phase === 'FREE_ROAD' ? ' (' + s.free_roads + ' left)' : ''}
          </strong>
          {kind && <button onClick={() => setKind('')}>Cancel</button>}
        </div>
        <Board
          board={s.board}
          state={s}
          moves={s.phase === 'MAIN' ? find(kind) : s.actions}
          choose={choose}
        />
        <Roll s={s} />
      </section>
      <aside className="right">
        {watch ? (
          <Playback s={s} send={send} />
        ) : (
          <>
            <section className="panel grid gap-3">
              <h3>
                <Boxes />
                My hand
              </h3>
              <Stock values={s.resources} />
              {find('ROLL').map((m) => (
                <button className="primary" key={m.id} onClick={() => act(m)}>
                  <Dices />
                  Roll dice
                </button>
              ))}
              <div className="flex gap-2">
                <button
                  className="secondary grow"
                  disabled={!find('TRADE').length}
                  onClick={() => setChoices(find('TRADE'))}
                >
                  Trade
                </button>
                <button
                  className="secondary grow"
                  disabled={!find('END_TURN').length}
                  onClick={() => act(find('END_TURN')[0])}
                >
                  End turn
                </button>
              </div>
            </section>
            <section className="panel">
              <h3>
                <Award />
                Development
              </h3>
              {s.dev_counts[s.player!] === 0 ? (
                <p className="muted">No cards yet</p>
              ) : (
                cards.map((name, i) => {
                  const options = find(devKinds[i])
                  return (
                    s.dev_cards[i] > 0 && (
                      <button
                        key={i}
                        className="card"
                        disabled={!options.length}
                        onClick={() => (i >= 2 ? setChoices(options) : act(options[0]))}
                      >
                        {name} × {s.dev_cards[i]}{' '}
                        <b>{options.length ? 'Play' : i === 4 ? '+ VP' : ''}</b>
                      </button>
                    )
                  )
                })
              )}
            </section>
          </>
        )}
        <section className="panel">
          <h3>
            <House />
            Build costs
          </h3>
          {costs.map(({ name, kind: k, icon: Icon, cost }) => (
            <button
              key={k}
              className="cost"
              aria-pressed={kind === k}
              disabled={!find(k).length || s.phase !== 'MAIN'}
              onClick={() => (k === 'BUY_DEV' ? act(find(k)[0]) : setKind(kind === k ? '' : k))}
            >
              <Icon size={16} />
              {name}
              <span className="ml-auto" />
              {cost.flatMap((n, i) =>
                Array.from({ length: n }, (_, j) => <ResourceSymbol key={i * 10 + j} id={i} />),
              )}
            </button>
          ))}
        </section>
        <section className="panel">
          <h3>
            <Landmark />
            Bank
          </h3>
          <Stock values={s.bank} />
          <small>{s.deck_size} development cards</small>
        </section>
      </aside>
      {current && s.phase === 'DISCARD' && <Choices s={s} moves={s.actions} act={act} />}
      {!!choices.length && <Choices s={s} moves={choices} act={act} close={() => setChoices([])} />}
      {s.scores && <Finish s={s} exit={exit} />}
    </main>
  )
}
