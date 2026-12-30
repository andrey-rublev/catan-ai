import { useContext, useEffect, useState } from 'react'
import { ArrowRight, ChevronRight, UsersRound } from 'lucide-react'
import { Board } from './Board'
import { percent } from './Coach'
import type { Archive } from './History'
import { OpenMistakes } from './Mistakes'
import { Modal } from './Modal'
import { colors, names, type Move, type Session } from './types'

type Item = { index: number; gap: number; reason: string; moves: (Move & { chance: number })[] }
type Review =
  | { status: 'screen' | 'verify'; done: number; total: number }
  | { status: 'done'; compared: number; matched: number; items: Item[]; practice?: boolean }
  | { status: 'medium' | 'timeout' | 'error' }

export function Handoff({
  seat,
  color,
  review,
  show,
}: {
  seat: number
  color: number
  review?: boolean
  show: () => void
}) {
  const subject = review ? 'review' : 'hand'
  return (
    <div className="paper handoff" role="status">
      <div className="seal" style={{ background: colors[color] }}>
        <UsersRound size={32} />
      </div>
      <small>Pass the device · Seat {seat + 1}</small>
      <h2>Pass to {names[color]}</h2>
      <p>
        Only {names[color]} should see this {subject}.
      </p>
      <button autoFocus className="primary" onClick={show}>
        Show my {subject} <ArrowRight />
      </button>
    </div>
  )
}

function position(game: Archive, item: Item) {
  const turn = game.steps[item.index].turn
  return turn ? 'Turn ' + turn : 'Setup ' + (item.index + 1)
}

function Comparison({ game, item, close }: { game: Archive; item: Item; close: () => void }) {
  const [selected, select] = useState(1)
  const step = game.steps[item.index]
  return (
    <Modal title={position(game, item) + ' · Before your move'} close={close}>
      <div className="decision-board">
        <Board
          board={game.board}
          state={{ ...step, seats: game.seats, colors: game.colors, player: null, roll: null }}
          hints={item.moves}
          selected={selected}
        />
      </div>
      <small>Estimated win chance</small>
      {item.moves.map((move, i) => (
        <button
          key={move.id}
          className="pick"
          aria-pressed={selected === i}
          onClick={() => select(i)}
        >
          <b>{i + 1}</b>
          <span>
            {i ? 'Better' : 'Played'} · {move.label}
          </span>
          <strong>{percent(move.chance)}</strong>
        </button>
      ))}
      <p className="mt-2">{item.reason}</p>
    </Modal>
  )
}

const unavailable = 
  'Decision review needs the standard island, four seats and a working Hard model.'

function Decisions({ game, token }: { game: Archive; token: string }) {
  const practice = useContext(OpenMistakes)
  const [data, update] = useState<Review>()
  const [item, inspect] = useState<Item>()
  useEffect(() => {
    const url = new URL('/api/games/' + game.id + '/review', location.href)
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = new WebSocket(url)
    let complete = false
    socket.onopen = () => socket.send(token)
    socket.onmessage = (event) => {
      const frame: Review = JSON.parse(event.data)
      complete = frame.status !== 'screen' && frame.status !== 'verify'
      update(frame)
    }
    socket.onclose = () => {
      if (!complete) update({ status: 'error' })
    }
    return () => {
      socket.onclose = null
      socket.close()
    }
  }, [game.id, token])
  if (data?.status === 'medium') return <small>{unavailable}</small>
  if (data?.status === 'timeout' || data?.status === 'error')
    return (
      <p role="status">
        Decision review {data.status === 'timeout' ? 'reached its time limit' : 'unavailable'}.
      </p>
    )
  return (
    <section className="decisions">
      <h3>Your decisions</h3>
      {data?.status === 'done' ? (
        <>
          <small role="status">
            {data.compared} compared · {data.matched} matched the coach’s first choice
          </small>
          {data.items.length === 0 ? (
            <p>No clear mistakes were found.</p>
          ) : (
            <>
              <small>Estimated win chance · largest losses first</small>
              {data.items.map((row) => (
                <button className="moment" key={row.index} onClick={() => inspect(row)}>
                  <span>
                    <strong>
                      {position(game, row)} · {(100 * row.gap).toFixed(1)} percentage points lost
                    </strong>
                    {row.moves.map((move, i) => (
                      <span key={move.id}>
                        {i ? 'Better' : 'Played'} · {move.label} ({percent(move.chance)})
                      </span>
                    ))}
                    <small>{row.reason}</small>
                  </span>
                  <ChevronRight size={16} />
                </button>
              ))}
            </>
          )}
          {data.practice && (
            <button className="secondary" onClick={practice}>
              Practice your mistakes <ArrowRight size={16} />
            </button>
          )}
          {item && <Comparison game={game} item={item} close={() => inspect(undefined)} />}
        </>
      ) : (
        <small role="status">
          {data && 'done' in data
            ? (data.status === 'screen' ? 'Comparing decisions' : 'Checking estimates') +
              ' · ' +
              data.done +
              ' of ' +
              data.total
            : 'Preparing estimates…'}
        </small>
      )}
    </section>
  )
}

export function PrivateReview({ game, tokens }: { game: Archive; tokens: Session['tokens'] }) {
  const seats = Object.entries(tokens)
  const [token, choose] = useState('')
  const [ready, reveal] = useState(false)
  if (game.seats.length !== 4 || (!game.pending && !game.steps[0].chances))
    return <small>{unavailable}</small>
  if (seats.length === 1) return <Decisions game={game} token={seats[0][0]} />
  return (
    <div className="flex gap-2 flex-wrap items-center mt-3">
      <h3>Your decisions</h3>
      {seats.map(([key, seat]) => (
        <button className="secondary" key={seat} onClick={() => choose(key)}>
          Review as {names[game.colors[seat!]]}
        </button>
      ))}
      {token && (
        <Modal
          title="Private review"
          close={() => {
            choose('')
            reveal(false)
          }}
        >
          {ready ? (
            <Decisions game={game} token={token} />
          ) : (
            <Handoff
              review
              seat={tokens[token]!}
              color={game.colors[tokens[token]!]}
              show={() => reveal(true)}
            />
          )}
        </Modal>
      )}
    </div>
  )
}
