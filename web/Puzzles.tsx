import { useContext, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowRight, CalendarDays, Check, ChevronRight, Map, Play, RotateCcw } from 'lucide-react'
import { percent } from './Coach'
import { Announcer } from './Modal'
import { Settings } from './Preferences'
import { Mistakes, ReviewFeedback, type ReviewAnswer } from './Mistakes'
import { Game } from './Table'
import { usePlayback } from './playback'
import { colors, names, type Frame, type Move } from './types'
import './puzzles.css'

type Progress = {
  solved: number
  rating: number
  streak: number
  attempts: Record<string, boolean>
  themes: Record<string, { right: number; total: number }>
}
type Daily = { date: string; ids: string[]; progress: Progress }
type Themes = Record<string, { name: string; ids: string[] }>
type Position = {
  id: string
  theme?: string
  difficulty?: number
  question: string
  frame: Frame
}
type Result = {
  correct: boolean
  best: number
  chances: Record<number, number>
  explanation: string
  after: Frame
  progress?: Progress
}
type Series = {
  ids: string[]
  index: number
  daily: boolean
  own?: boolean
  // Openings are endless: each new island is added when the player asks for it.
  openings?: boolean
}

const folder = (series?: Series) =>
  series?.own ? 'mistakes/' : series?.openings ? 'openings/' : ''

async function request<T>(path: string, action?: number): Promise<T> {
  const response = await fetch(
    '/api/puzzles/' + path,
    action === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action }),
        },
  )
  if (!response.ok) throw Error()
  return response.json()
}

function practice(theme: Themes[string], progress: Progress): Series {
  const { attempts } = progress
  const ids = [...theme.ids].sort((a, b) => Number(a in attempts) - Number(b in attempts))
  return { ids, index: 0, daily: false }
}

export function Puzzles({ initialTheme }: { initialTheme?: string }) {
  const requested = useRef(initialTheme)
  const focusMistakes = useRef(initialTheme === 'mistakes')
  const [data, setData] = useState<Daily>()
  const [themes, setThemes] = useState<Themes>()
  const [series, setSeries] = useState<Series>()
  const [position, setPosition] = useState<Position>()
  const [error, setError] = useState(false)
  const [retry, setRetry] = useState(0)
  const id = series?.ids[series.index]
  const path = folder(series)
  useEffect(() => {
    let active = true
    setError(false)
    setPosition(undefined)
    if (id)
      request<Position>(path + id)
        .then((p) => {
          if (active) setPosition(p)
        })
        .catch(() => active && setError(true))
    else
      Promise.all([request<Daily>('daily'), request<Themes>('themes')])
        .then(([day, list]) => {
          if (active) {
            setData(day)
            setThemes(list)
            const theme = requested.current
            if (theme && list[theme]) setSeries(practice(list[theme], day.progress))
            requested.current = undefined
          }
        })
        .catch(() => active && setError(true))
    return () => {
      active = false
    }
  }, [id, path, retry])
  async function newIsland() {
    const { id: fresh } = await request<{ id: string }>('openings/new')
    setSeries((old) => {
      const ids = old?.openings ? [...old.ids, fresh] : [fresh]
      return { ids, index: ids.length - 1, daily: false, openings: true }
    })
  }
  if (error)
    return (
      <main className="waiting">
        <p role="alert">Couldn’t load the puzzles.</p>
        {series && (
          <button className="glass" onClick={() => setSeries(undefined)}>
            All puzzles
          </button>
        )}
        <button className="glass" onClick={() => setRetry(retry + 1)}>
          Try again
        </button>
      </main>
    )
  if (!data || !themes || (id && position?.id !== id))
    return (
      <main className="waiting" role="status">
        Loading puzzles…
      </main>
    )
  if (series && position) {
    const back = () => {
      setSeries(undefined)
      setData(undefined)
    }
    return (
      <Round
        key={position.id}
        position={position}
        series={series}
        title={
          series.own
            ? 'Your mistakes'
            : series.openings
              ? 'Fresh islands'
              : themes[position.theme!].name
        }
        back={back}
        next={() =>
          series.openings
            ? void newIsland().catch(() => setError(true))
            : series.index + 1 === series.ids.length
              ? back()
              : setSeries({ ...series, index: series.index + 1 })
        }
      />
    )
  }
  const { rating, streak, attempts, solved } = data.progress
  const index = data.ids.findIndex((i) => !(i in attempts))
  return (
    <main className="puzzle-menu">
      <section className="paper">
        <div className="puzzle-title">
          <h1>Puzzles</h1>
          <b>{solved} solved</b>
        </div>
        <div className="puzzle-pair">
          <div className="daily-card">
            <div>
              <CalendarDays size={20} /> Daily set <span>{data.date} UTC</span>
            </div>
            <div className="puzzle-track" aria-label="Daily progress" role="group">
              {data.ids.map((i, n) => (
                <span
                  key={i}
                  aria-label={
                    'Puzzle ' +
                    (n + 1) +
                    (i in attempts ? (attempts[i] ? ' correct' : ' missed') : ' pending')
                  }
                  role="img"
                  className={i in attempts ? 'done' : ''}
                >
                  {attempts[i] ? <Check /> : i in attempts ? '×' : n + 1}
                </span>
              ))}
            </div>
            <button
              autoFocus={!focusMistakes.current}
              className="primary"
              onClick={() =>
                setSeries({
                  ids: data.ids,
                  index: Math.max(0, index),
                  daily: true,
                })
              }
            >
              {index < 0 ? 'Replay daily set' : index ? 'Continue daily set' : 'Play daily set'}
              <ArrowRight />
            </button>
          </div>
          <Mistakes
            focus={focusMistakes.current}
            start={(ids) => {
              focusMistakes.current = true
              setSeries({ ids, index: 0, daily: false, own: true })
            }}
          />
        </div>
        <div className="puzzle-record">
          <b>Rating {rating}</b>
          <b>{streak} day streak</b>
        </div>
        <p>
          Finish all five to keep your streak. Only your first answer per puzzle each day counts.
        </p>
        <FreshIslands start={newIsland} />
        <h2>Practice a theme</h2>
        {Object.entries(themes).map(([key, t]) => {
          const row = data.progress.themes[key]
          return (
            <button
              key={key}
              className="practice"
              onClick={() => setSeries(practice(t, data.progress))}
            >
              {t.name}
              <span>
                {row
                  ? Math.round((100 * row.right) / row.total) + '% correct'
                  : t.ids.length + ' puzzles'}
              </span>
              <ChevronRight size={16} />
            </button>
          )
        })}
      </section>
    </main>
  )
}

function FreshIslands({ start }: { start: () => Promise<void> }) {
  const [status, setStatus] = useState<'idle' | 'busy' | 'failed'>('idle')
  return (
    <section className="fresh-card" aria-labelledby="fresh-title">
      <div>
        <h2 id="fresh-title">
          <Map size={18} /> Fresh islands
        </h2>
        <p>
          Practice starting settlements on a new island every time. Hard compares your site with the
          best ones. No rating or streak changes.
        </p>
        {status === 'failed' && (
          <p role="alert">Couldn’t start. This practice needs the Hard AI on this computer.</p>
        )}
      </div>
      <button
        className="secondary"
        disabled={status === 'busy'}
        onClick={() => {
          setStatus('busy')
          start().catch(() => setStatus('failed'))
        }}
      >
        {status === 'busy' ? 'Starting…' : 'Start practice'} <ArrowRight size={17} />
      </button>
    </section>
  )
}

function Round({
  position: p,
  series,
  title,
  next,
  back,
}: {
  position: Position
  series: Series
  title: string
  next: () => void
  back: () => void
}) {
  const [answerData, setResult] = useState<Result | ReviewAnswer>()
  const result = answerData && !('played' in answerData) ? answerData : undefined
  const [choice, setChoice] = useState<number>()
  const [error, setError] = useState(false)
  const { state, receive } = usePlayback(useContext(Settings).motion, p.id)
  const prompt = useRef<HTMLHeadingElement>(null)
  const reveal = useRef<HTMLElement>(null)
  const s = state ?? p.frame
  const player = p.frame.current_player
  const shown = s.rev !== p.frame.rev
  const moves = p.frame.actions
  const best = moves.find((m) => m.id === answerData?.best)
  useLayoutEffect(() => {
    receive(p.frame)
  }, [p.id])
  useLayoutEffect(() => {
    if (answerData) {
      reveal.current?.focus({ preventScroll: true })
      reveal.current?.scrollIntoView({ block: 'nearest' })
    } else {
      window.scrollTo(0, 0)
      prompt.current?.focus({ preventScroll: true })
    }
  }, [answerData])
  async function answer(action: number) {
    if (choice !== undefined) return
    setChoice(action)
    setError(false)
    try {
      const path = folder(series) + p.id + '/answer'
      setResult(await request<Result | ReviewAnswer>(path, action))
    } catch {
      setChoice(undefined)
      setError(true)
    }
  }
  function again() {
    receive(p.frame)
    setChoice(undefined)
    setResult(undefined)
  }
  const question = (
    <>
      <div className="puzzle-step">
        {series.daily ? 'Daily' : 'Practice'} {series.index + 1}
        {!series.openings && ' / ' + series.ids.length} · {title}
        {p.difficulty !== undefined &&
          ' · ' + (p.difficulty < 60 ? 'Easy' : p.difficulty < 75 ? 'Medium' : 'Hard')}
      </div>
      <h1 ref={prompt} tabIndex={-1} className="puzzle-question" aria-live="polite">
        <i className="dot" style={{ background: colors[player] }} />
        {names[player]} to move. {p.question}
      </h1>
      {error && <p role="alert">Couldn’t check your answer. Choose a move to retry.</p>}
    </>
  )
  const footer = (
    <div className="puzzle-nav">
      <button className="glass" onClick={back}>
        All puzzles
      </button>
      <div className="puzzle-scores">
        <b>VP</b>
        {(s.scores ?? s.visible_vp).map((n, i) => (
          <span
            key={i}
            data-gain={i}
            aria-label={names[i] + ' ' + (i === player ? s.my_vp : n) + ' VP'}
            role="img"
          >
            <i className="dot" style={{ background: colors[i] }} />
            {names[i][0]} {i === player ? s.my_vp : n}
          </span>
        ))}
      </div>
    </div>
  )
  const personal = answerData && 'played' in answerData && (
    <ReviewFeedback
      result={answerData}
      moves={moves}
      choice={choice!}
      next={next}
      last={series.index + 1 === series.ids.length}
    />
  )
  const feedback = result && best && (
    <section
      ref={reveal}
      tabIndex={-1}
      className="panel puzzle-reveal"
      aria-labelledby="verdict"
      aria-describedby="solution reason"
    >
      <h2 id="verdict">
        {!result.correct
          ? 'Not quite'
          : series.openings && choice !== result.best
            ? 'Close enough'
            : 'Correct!'}
        {result.progress && <span>Rating {result.progress.rating}</span>}
      </h2>
      <strong id="solution">Best move · {moveLabel(best)}</strong>
      <p id="reason">{result.explanation}</p>
      <Chart moves={moves} choice={choice!} result={result} />
      {shown && (
        <p role="status">
          {s.winner === player ? 'You win with ' : 'You now have '}
          {s.my_vp} VP.
        </p>
      )}
      <div className="puzzle-tools">
        <button
          className="secondary"
          disabled={shown}
          onClick={() => {
            receive(result.after)
            document.querySelector('.puzzle .island')?.scrollIntoView({ block: 'nearest' })
          }}
        >
          <Play size={15} />
          {shown ? 'Played' : 'Show me'}
        </button>
        <button className="secondary" onClick={again}>
          <RotateCcw size={15} />
          Try again
        </button>
      </div>
      <button className="primary" onClick={next}>
        {series.openings
          ? 'Next island'
          : series.index + 1 === series.ids.length
            ? 'Finish set'
            : 'Next puzzle'}
        <ArrowRight />
      </button>
    </section>
  )
  return (
    <>
      <Announcer />
      <Game
        s={
          choice === undefined
            ? s
            : {
                ...s,
                actions: [],
                offer: null,
                phase: s.phase === 'DISCARD' ? 'MAIN' : s.phase,
              }
        }
        puzzle={{
          heading: question,
          footer,
          reveal: personal || feedback,
          best: shown ? undefined : best,
        }}
        send={(data) => {
          if ('action' in data && typeof data.action === 'number') void answer(data.action)
        }}
        exit={back}
      />
    </>
  )
}

function moveLabel(m: Move) {
  if (m.kind === 'MOVE_ROBBER')
    return 'Tile ' + (m.a + 1) + (m.b >= 0 ? ' · steal from ' + names[m.b] : '')
  return m.label
    .replace(/^Build (.)/, (_, first: string) => first.toUpperCase())
    .replace('Buy development card', 'Buy dev card')
}

function Chart({ moves, choice, result }: { moves: Move[]; choice: number; result: Result }) {
  const { best, chances } = result
  const top = moves.filter((m) => m.id in chances).sort((a, b) => chances[b.id] - chances[a.id])
  const rows = top.slice(0, 3)
  if (!rows.some((m) => m.id === choice)) rows[2] = moves.find((m) => m.id === choice)!
  return (
    <figure>
      <figcaption>Estimated win chance</figcaption>
      {rows.map((m) => (
        <div key={m.id} className={m.id === best ? 'top-move' : ''}>
          <div>
            {moveLabel(m)}
            {m.id === choice ? ' (you)' : ''}
            <b>{percent(chances[m.id])}</b>
          </div>
          <div className="chance-track">
            <i style={{ width: percent(chances[m.id]) }} />
          </div>
        </div>
      ))}
    </figure>
  )
}
