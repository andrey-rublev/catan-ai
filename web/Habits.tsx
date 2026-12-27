import { useEffect, useRef, useState } from 'react'
import { BookOpen, ChevronRight, Hexagon, Puzzle, Trash2 } from 'lucide-react'
import { Modal } from './Modal'
import { RuleTopic, topics } from './Rules'
import './habits.css'

const themes = {
  opening: ['Opening placement', 'opening', 'Opening placement'],
  road: ['Roads', 'road', 'Longest road'],
  settlement: ['Settlements', 'build', 'Build or buy'],
  city: ['Cities', 'build', 'Build or buy'],
  card: ['Development cards', 'build', 'Build or buy'],
  robber: ['Robber moves', 'robber', 'Robber & steal'],
  bank_trade: ['Bank trades', 'trade', 'Bank & ports'],
}
const rules = {
  player_trade: 'Player trades',
  discard: 'Discards',
  end_turn: 'Ending turns early',
}
const trends = { better: 'Improving', worse: 'Getting worse', unclear: 'No clear trend' }
type Row = {
  kind: keyof typeof themes | keyof typeof rules
  games: number
  points: number
  trend: keyof typeof trends
}
type Summary = { games: number; rows: Row[] }

function isRule(kind: Row['kind']): kind is keyof typeof rules {
  return kind in rules
}

async function request(method: 'GET' | 'DELETE', signal?: AbortSignal): Promise<Summary> {
  const response = await fetch('/api/profile/habits', { method, signal })
  if (!response.ok) throw Error()
  return response.json()
}

export function Habits({ practice }: { practice: (theme: string) => void }) {
  const [data, setData] = useState<Summary>()
  const [error, setError] = useState(false)
  const [topic, setTopic] = useState<keyof typeof topics>()
  const [confirm, setConfirm] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const heading = useRef<HTMLHeadingElement>(null)
  const cancel = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (confirm) cancel.current?.focus()
  }, [confirm])
  useEffect(() => {
    const stop = new AbortController()
    request('GET', stop.signal)
      .then(setData)
      .catch(() => {
        if (!stop.signal.aborted) setError(true)
      })
    return () => stop.abort()
  }, [])

  async function clear() {
    setDeleting(true)
    try {
      setData(await request('DELETE'))
      setError(false)
      setConfirm(false)
      requestAnimationFrame(() => heading.current?.focus())
    } catch {
      setError(true)
    } finally {
      setDeleting(false)
    }
  }

  const count = data?.games ?? 0
  return (
    <section className="habits" aria-labelledby="habit-title">
      <h3 id="habit-title" tabIndex={-1} ref={heading}>
        Your habits
      </h3>
      {!data ? (
        error ? (
          <p role="alert">Couldn’t read your reviews.</p>
        ) : (
          <p>Reading reviews…</p>
        )
      ) : count < 3 ? (
        <div className="habit-start">
          <div aria-hidden="true">
            {[0, 1, 2].map((i) => (
              <Hexagon key={i} fill={i < count ? 'var(--gold)' : 'none'} />
            ))}
          </div>
          <strong>
            {3 - count} more {count === 2 ? 'review' : 'reviews'} needed
          </strong>
          <p>
            After a four-seat solo game, let <b>Your decisions</b> finish in the recap. Reviews need
            the Hard model.
          </p>
        </div>
      ) : (
        <>
          <p>
            Last {count} reviewed games · Estimated win chance lost per game, in percentage points.
          </p>
          {!data.rows.length ? (
            <p>No single kind of mistake appeared in three games.</p>
          ) : (
            <ol>
              {data.rows.map(({ kind, points, games, trend }) => {
                const guide = isRule(kind)
                const title = guide ? rules[kind] : themes[kind][0]
                return (
                  <li key={kind}>
                    <button onClick={() => (guide ? setTopic(kind) : practice(themes[kind][1]))}>
                      <span className="habit-line">
                        <strong>{title}</strong>
                        <b>
                          {points.toFixed(1)} <span aria-hidden="true">pp</span>
                          <span className="sr-only">percentage points</span>
                        </b>
                      </span>
                      <span className="habit-track" aria-hidden="true">
                        <span style={{ width: (100 * points) / data.rows[0].points + '%' }} />
                      </span>
                      <span className="habit-line">
                        <span>
                          {games} games · <span data-trend={trend}>{trends[trend]}</span>
                        </span>
                        <span className="habit-action">
                          {guide ? (
                            <>
                              <BookOpen /> Read guide
                            </>
                          ) : (
                            <>
                              <Puzzle /> {themes[kind][2]}
                            </>
                          )}
                          <ChevronRight />
                        </span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ol>
          )}
          <small>
            Only mistakes listed in at least 3 games count. Trends compare the later half with the
            earlier half.
          </small>
        </>
      )}
      {count > 0 && (
        <button className="habit-delete" onClick={() => setConfirm(true)}>
          <Trash2 size={16} /> Delete habit records
        </button>
      )}
      {topic && (
        <Modal title="How to play" close={() => setTopic(undefined)}>
          <RuleTopic topic={topic} />
        </Modal>
      )}
      {confirm && (
        <Modal title="Delete habit records?" close={deleting ? undefined : () => setConfirm(false)}>
          <p>
            This permanently removes all solo review records and saved mistakes for this browser.
            Your rating, replays and daily puzzle progress stay intact.
          </p>
          {error && <p role="alert">Couldn’t delete your records. Try again.</p>}
          <div className="flex gap-3 mt-4">
            <button
              className="secondary"
              ref={cancel}
              disabled={deleting}
              onClick={() => setConfirm(false)}
            >
              Cancel
            </button>
            <button className="primary" disabled={deleting} onClick={clear}>
              Delete records
            </button>
          </div>
        </Modal>
      )}
    </section>
  )
}
