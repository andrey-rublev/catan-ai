import { useEffect, useState } from 'react'
import { Compass } from 'lucide-react'
import type { Move } from './types'

export type Tip = Move & { reason: string; chance: number | null }
export type Advice = { source: string; candidates: Tip[] }
export const percent = (n: number) => (n * 100).toFixed(1) + '%'

export function useCoach(game: string, token: string, rev: number, active: boolean) {
  const [data, setData] = useState<{ rev: number; result?: Advice }>()
  useEffect(() => {
    if (!active) return
    const stop = new AbortController()
    fetch('/api/games/' + game + '/coach', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token, rev }),
      signal: stop.signal,
    })
      .then(async (response) => {
        const result = await response.json()
        if (!stop.signal.aborted && result.rev === rev) setData({ rev, result })
        else if (!stop.signal.aborted && !result.stale) setData({ rev })
      })
      .catch(() => {
        if (!stop.signal.aborted) setData({ rev })
      })
    return () => stop.abort()
  }, [game, token, rev, active])
  return active && data?.rev === rev ? data : undefined
}

export function Coach({
  advice,
  message,
  select,
  selected = 0,
}: {
  advice?: Advice
  message?: string
  selected?: number
  select: (i: number) => void
}) {
  const tip = advice?.candidates[selected] ?? advice?.candidates[0]
  return (
    <section className="coach panel" aria-label="Coach advice" aria-live="polite">
      <h3>
        <Compass size={20} />
        Coach <small>{advice?.source ?? 'Analysis'}</small>
      </h3>
      {tip && advice ? (
        <>
          <p>{tip.reason}</p>
          {tip.chance != null && (
            <small>
              {advice.source === 'Move review'
                ? 'Win chance before this move'
                : 'Estimated win chance · #1 is the AI’s pick'}
            </small>
          )}
          {advice.candidates.map((m, i) => (
            <button key={m.id} className="pick" aria-pressed={tip === m} onClick={() => select(i)}>
              <b>{i + 1}</b>
              <span>{m.label}</span>
              {m.chance != null && <strong>{percent(m.chance)}</strong>}
            </button>
          ))}
          {advice.source === 'Medium' && (
            <small>Win estimates need the standard island and a trained model.</small>
          )}
        </>
      ) : (
        <p>{message ?? 'Considering moves… You can keep playing.'}</p>
      )}
    </section>
  )
}
