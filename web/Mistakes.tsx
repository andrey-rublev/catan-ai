import { createContext, useEffect, useRef, useState } from 'react'
import { ArrowRight, RotateCcw, Trash2 } from 'lucide-react'
import { percent } from './Coach'
import { Modal } from './Modal'
import type { Move } from './types'
import './mistakes.css'

export const OpenMistakes = createContext<() => void>(() => {})
type Entry = { id: string; due: string | null; turn: number; phase: string }
type List = { items: Entry[]; due: number }
export type ReviewAnswer = {
  played: number
  best: number
  chances: [number, number]
  explanation: string
  correct: boolean | null
  fresh: [number, number] | null
  due: string | null
}

function when(day: string) {
  return new Date(day).toLocaleDateString(undefined, {
    timeZone: 'UTC',
    month: 'short',
    day: 'numeric',
  })
}

export function Mistakes({ focus, start }: { focus: boolean; start: (ids: string[]) => void }) {
  const heading = useRef<HTMLHeadingElement>(null)
  const [data, setData] = useState<List>()
  const [error, setError] = useState(false)
  const [manage, setManage] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [retry, setRetry] = useState(0)
  const list = useRef<HTMLOListElement>(null)
  useEffect(() => {
    const stop = new AbortController()
    fetch('/api/puzzles/mistakes', { signal: stop.signal })
      .then((r) => {
        if (!r.ok) throw Error()
        return r.json()
      })
      .then((items: List) => {
        if (!stop.signal.aborted) setData(items)
      })
      .catch(() => {
        if (!stop.signal.aborted) setError(true)
      })
    return () => stop.abort()
  }, [retry])
  useEffect(() => {
    if (focus) heading.current?.focus()
  }, [focus])

  async function remove(entry: Entry, index: number) {
    if (!data) return
    setRemoving(true)
    setError(false)
    try {
      const r = await fetch('/api/puzzles/mistakes/' + entry.id, {
        method: 'DELETE',
      })
      if (!r.ok) throw Error()
      const items = data.items.filter((e) => e.id !== entry.id)
      setData({ items, due: data.due - Number(index < data.due) })
      if (!items.length) setManage(false)
      requestAnimationFrame(() => {
        const buttons = list.current?.querySelectorAll('button')
        const next = buttons?.[Math.min(index, buttons.length - 1)]
        ;(next ?? heading.current)?.focus()
      })
    } catch {
      setError(true)
    } finally {
      setRemoving(false)
    }
  }

  const next = data?.items[0]?.due
  return (
    <section className="mistakes-card" aria-labelledby="mistakes-title">
      <div className="mistakes-line">
        <h2 ref={heading} tabIndex={-1} id="mistakes-title">
          <RotateCcw size={18} /> Your mistakes
        </h2>
        {data && <b role="status">{data.due} due</b>}
      </div>
      {!data ? (
        error ? (
          <button
            className="secondary"
            onClick={() => {
              setError(false)
              setRetry(retry + 1)
            }}
          >
            Couldn’t load positions. Retry
          </button>
        ) : (
          <p>Checking saved moves…</p>
        )
      ) : !data.items.length ? (
        <p>
          Finish a four-seat solo game with Hard available. Let <b>Your decisions</b> finish in the
          recap to save any costly moves here.
        </p>
      ) : (
        <>
          {!data.due && (
            <p>{next ? 'Next practice on ' + when(next) + ' (UTC).' : 'All positions finished.'}</p>
          )}
          <small>No rating or streak changes.</small>
          <p>
            Retry misses tomorrow and repeat correct moves after 3 days, then 10 days, to finish.
          </p>
          <div className="mistakes-line">
            {data.due > 0 && (
              <button
                className="primary"
                onClick={() => start(data.items.slice(0, data.due).map((e) => e.id))}
              >
                Practice now <ArrowRight size={17} />
              </button>
            )}
            <button
              className="secondary"
              onClick={() => {
                setError(false)
                setManage(true)
              }}
            >
              Manage ({data.items.length})
            </button>
          </div>
          {manage && (
            <Modal title="Saved positions" close={removing ? undefined : () => setManage(false)}>
              <p>Removing a position leaves your habit records intact.</p>
              {error && <p role="alert">Couldn’t remove the position. Try again.</p>}
              <ol className="mistakes-list" ref={list}>
                {data.items.map((entry, i) => {
                  const label = entry.turn
                    ? 'Turn ' + entry.turn
                    : entry.phase === 'SETUP_ROAD'
                      ? 'Opening road'
                      : 'Opening settlement'
                  return (
                    <li className="mistakes-line" key={entry.id}>
                      <span>
                        {i + 1}. {label}
                        <small>
                          {!entry.due
                            ? 'Finished'
                            : i < data.due
                              ? 'Due now'
                              : 'Due ' + when(entry.due)}
                        </small>
                      </span>
                      <button
                        className="secondary"
                        disabled={removing}
                        onClick={() => remove(entry, i)}
                        aria-label={'Remove position ' + (i + 1) + ', ' + label}
                      >
                        <Trash2 size={15} /> Remove
                      </button>
                    </li>
                  )
                })}
              </ol>
            </Modal>
          )}
        </>
      )}
    </section>
  )
}

export function ReviewFeedback({
  result,
  moves,
  choice,
  next,
  last,
}: {
  result: ReviewAnswer
  moves: Move[]
  choice: number
  next: () => void
  last: boolean
}) {
  const reveal = useRef<HTMLElement>(null)
  useEffect(() => {
    reveal.current?.focus({ preventScroll: true })
    reveal.current?.scrollIntoView({ block: 'nearest' })
  }, [])
  const { played, best, correct, fresh, chances, due } = result
  const label = (id: number) => moves.find((m) => m.id === id)!.label
  const third = choice !== played && choice !== best
  return (
    <section
      ref={reveal}
      tabIndex={-1}
      className="panel puzzle-reveal mistakes-result"
      aria-labelledby="verdict"
      aria-describedby="comparison reason"
    >
      <h2 id="verdict">
        {correct === null
          ? 'Not measured'
          : !correct
            ? 'Not quite'
            : third
              ? 'No clear loss'
              : 'Correct!'}
      </h2>
      <div id="comparison">
        {third && (
          <p>
            You chose <b>{label(choice)}</b>. The review didn’t compare this move.{' '}
            {fresh ? (
              <>
                On 20 fresh deals, Hard estimated {percent(fresh[0])} for your choice and{' '}
                {percent(fresh[1])} for the review’s better move.{' '}
                {correct && 'This counts as right.'}
              </>
            ) : (
              'Hard is unavailable, so this stays due.'
            )}
          </p>
        )}
        <figure>
          <figcaption>Game review · Estimated win chance</figcaption>
          {[played, best].map((id, i) => (
            <div key={id} className={i ? 'top-move' : ''}>
              <div>
                <span>
                  {i ? 'Better' : 'Played'} · {label(id)}
                  {choice === id && ' (your answer)'}
                </span>
                <b>{percent(chances[i])}</b>
              </div>
              <div className="chance-track">
                <i style={{ width: percent(chances[i]) }} />
              </div>
            </div>
          ))}
        </figure>
      </div>
      <p id="reason">{result.explanation}</p>
      {correct !== null && (
        <strong>{due ? 'Due again ' + when(due) + ' (UTC)' : 'Position finished'}</strong>
      )}
      <button className="primary" onClick={next}>
        {last ? 'Finish set' : 'Next puzzle'} <ArrowRight />
      </button>
    </section>
  )
}
