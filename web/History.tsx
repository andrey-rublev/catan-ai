import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, Download, History, Map, Upload } from 'lucide-react'
import { PrivateReview } from './GameReview'
import { Scorebook, Awards, type Recap } from './Recap'
import { Board } from './Board'
import { Coach, percent, type Advice } from './Coach'
import { Modal } from './Modal'
import { Journal } from './Standings'
import { reusable, type Island } from './setup'
import { colors, names, type Frame, type Session, type BoardData } from './types'

type Result = Pick<Frame, 'colors' | 'winner'> & { id: string; date: string; scores: number[] }
type Summary = Result & { turn: number; moves: number }
type Step = Pick<
  Frame,
  'turn' | 'phase' | 'current_player' | 'owners' | 'roads' | 'buildings' | 'robber' | 'visible_vp'
> & { event: string; coach: Advice | null; chances: number[] | null; dice_roll: number }
export type Archive = Result & {
  board: BoardData
  seed: number
  separate_red: boolean
  island?: string | null
  seats: string[]
  steps: Step[]
  recap?: Recap | null
  /** Average income from the rolls made and its standard deviation, per seat. */
  luck: { expected: number; spread: number }[]
  pending: boolean
}
export type Open = (data: Archive, index?: number) => void
const url = (id: string) => '/api/history/' + id
const winner = (game: Result) =>
  game.winner === null ? 'Draw' : names[game.colors[game.winner]] + ' wins'
const inks = ['#b53723', '#175fa6', '#925600', '#7041aa'].map(
  (hex, i) => 'var(--ink' + i + ', ' + hex + ')',
)

async function load(id: string): Promise<Archive> {
  const r = await fetch(url(id))
  if (!r.ok) throw Error()
  return r.json()
}

function useReplay(id: string, initial?: Archive) {
  const [data, setData] = useState(initial)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (initial && !initial.pending) return
    let timer = 0,
      live = true
    async function refresh() {
      try {
        const next = await load(id)
        if (!live) return
        setData(next)
        if (next.pending) timer = window.setTimeout(refresh, 1300)
      } catch {
        if (live) setFailed(true)
      }
    }
    refresh()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [id, initial])
  return { data, failed }
}

function Export({ id }: { id: string }) {
  return (
    <a className="export" download href={url(id) + '/export'}>
      <Download size={16} />
      Export
    </a>
  )
}

export function Library({ close, open }: { close: () => void; open: Open }) {
  const [list, setList] = useState<Summary[]>()
  const [error, setError] = useState('')
  useEffect(() => {
    fetch('/api/history')
      .then((r) => r.json())
      .then(setList)
      .catch(() => setError('Could not load saved games.'))
  }, [])
  async function show(id: string) {
    try {
      open(await load(id))
    } catch {
      setError('Could not open this replay.')
    }
  }
  async function upload(file: File) {
    try {
      const payload = JSON.parse(await file.text())
      const r = await fetch('/api/history/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!r.ok) throw Error()
      await show((await r.json()).id)
    } catch {
      setError('Choose an exported Catan AI game in JSON format.')
    }
  }
  return (
    <Modal title="Game history" close={close}>
      <div className="library">
        <label className="secondary upload">
          <Upload size={16} />
          Import game
          <input
            type="file"
            accept=".json,application/json"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) upload(file)
              e.target.value = ''
            }}
          />
        </label>
        {error && <p role="alert">{error}</p>}
        {list?.length === 0 && <p>Finished games on this computer will appear here.</p>}
        {list?.map((game) => (
          <div className="record" key={game.id}>
            <button onClick={() => show(game.id)}>
              <History size={18} />
              <span>
                {winner(game)} · {game.moves} moves
                <small>
                  {new Date(game.date).toLocaleString()} · {game.scores.length} players
                </small>
              </span>
            </button>
            <Export id={game.id} />
          </div>
        ))}
      </div>
    </Modal>
  )
}

function Chart({
  game,
  index,
  jump,
  inspect,
}: {
  game: Archive
  index: number
  jump: (i: number) => void
  inspect?: (i: number) => void
}) {
  const { steps, seats, colors: palette } = game
  const last = steps.length - 1
  const [highlight, setHighlight] = useState<number>()
  const neural = !!steps[0].chances
  const rows = steps.map((s, i) =>
    neural ? (s.chances ?? steps[0].chances!) : i === last ? game.scores : s.visible_vp,
  )
  const scale = neural ? 1 : Math.max(10, ...game.scores)
  const moments = rows
    .slice(1)
    .map((row, i) => {
      // Revealing hidden points at game end is not a gain from the last move.
      const after = neural ? row : steps[i + 1].visible_vp
      const delta = after.map((value, p) => value - rows[i][p])
      const p = delta.reduce((best, d, j) => (Math.abs(d) > Math.abs(delta[best]) ? j : best), 0)
      return { i: i + 1, p, d: delta[p] }
    })
    .filter((m) => m.d !== 0)
    .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
    .slice(0, 3)
  const seat = (i: number) => names[palette[i]]
  const x = (i: number) => 35 + (i * 361) / last
  const y = (v: number) => 106 - (96 * v) / scale
  return (
    <section className="chart">
      <h3>
        {neural ? 'Win chance' : 'Victory points'}{' '}
        <small>
          Move {index} / {last}
        </small>
      </h3>
      <svg
        viewBox="0 0 404 120"
        role="img"
        aria-label={
          neural ? 'Win chance by move for each player' : 'Visible score by move for each player'
        }
      >
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <text x="30" y={y(t * scale) + 4} textAnchor="end" fontSize="12" fill="#395766">
              {neural ? t * 100 + '%' : t * scale}
            </text>
            <path d={`M35 ${y(t * scale)}H396`} stroke="#ccc6b4" />
          </g>
        ))}
        {seats.map((_, p) => (
          <polyline
            key={p}
            points={rows.map((row, i) => [x(i), y(row[p])].join(',')).join(' ')}
            stroke={inks[palette[p]]}
            strokeDasharray={['none', '7 2', '2 2', '7 2 2 2'][p]}
            strokeWidth={highlight === p ? 2.7 : 1.8}
            opacity={highlight === undefined || highlight === p ? 1 : 0.14}
            strokeLinejoin="round"
            fill="none"
          />
        ))}
        {moments.map(({ i, p }) => (
          <circle
            key={i}
            cx={x(i)}
            cy={y(rows[i][p])}
            r="3.3"
            stroke="white"
            strokeWidth="1.2"
            fill={inks[palette[p]]}
            opacity={highlight === undefined || highlight === p ? 1 : 0.14}
          />
        ))}
        <path d={`M${x(index)} 6v104`} stroke="#153448" strokeDasharray="3 2" />
      </svg>
      {inspect && (
        <input
          type="range"
          min="0"
          max={last}
          value={index}
          aria-label="Inspect move"
          aria-valuetext={
            'Move ' +
            index +
            ', ' +
            rows[index].map((v, p) => seat(p) + ' ' + (neural ? percent(v) : v + ' VP')).join(', ')
          }
          onChange={(e) => inspect(+e.target.value)}
        />
      )}
      <div className="legend" aria-live="polite">
        {seats.map((_, p) => (
          <button
            key={p}
            style={{ color: inks[palette[p]] }}
            aria-pressed={highlight === p}
            title={'Highlight ' + seat(p)}
            onClick={() => setHighlight(highlight === p ? undefined : p)}
          >
            {seat(p)} <b>{neural ? percent(rows[index][p]) : rows[index][p] + ' VP'}</b>
          </button>
        ))}
      </div>
      <small>
        {neural
          ? 'Each player sees different cards, so estimates may not add up to 100%.'
          : game.pending
            ? 'Calculating win chances…'
            : 'Win estimates need the standard island and a trained model.'}
      </small>
      <h3>Key moments</h3>
      {neural && <small>Changes in percentage points</small>}
      {moments.map(({ i, p, d }) => (
        <button key={i} className="moment" title={'Replay move ' + i} onClick={() => jump(i)}>
          <span>
            {steps[i - 1].turn ? 'Turn ' + steps[i - 1].turn : 'Setup ' + i} ·{' '}
            {seat(steps[i - 1].current_player)} {steps[i].event}
          </span>
          <b style={{ color: inks[palette[p]] }}>
            {seat(p)} {d > 0 ? '+' : ''}
            {neural ? (100 * d).toFixed(1) + ' pp' : d + ' VP'}
          </b>
          <ChevronRight size={15} />
        </button>
      ))}
    </section>
  )
}

export function Analysis({
  game,
  open,
  s,
  tokens,
}: {
  tokens?: Session['tokens']
  game: string
  open: Open
  s: Frame
}) {
  const { data, failed } = useReplay(game)
  const [index, setIndex] = useState<number>()
  const scores = (
    <ol className="my-3">
      {s.scores!.map((score, p) => (
        <li key={p}>
          {names[s.colors[p]]} · {score} VP
        </li>
      ))}
    </ol>
  )
  if (!data)
    return failed ? (
      <>
        {scores}
        <p>Game history unavailable.</p>
      </>
    ) : (
      <p role="status">Loading match analysis…</p>
    )
  const last = data.steps.length - 1
  return (
    <>
      {tokens && <PrivateReview game={data} tokens={tokens} />}
      <div className="recap-grid">
        {data.recap ? <Scorebook game={data} /> : scores}
        <div className="analysis">
          <Chart game={data} index={index ?? last} inspect={setIndex} jump={(i) => open(data, i)} />
          {data.recap && <Awards game={data} jump={(i) => open(data, i)} />}
          <div className="flex gap-4 items-center">
            <button className="secondary grow" onClick={() => open(data, index ?? 0)}>
              <History size={16} />
              Replay game
            </button>
            <Export id={game} />
          </div>
        </div>
      </div>
    </>
  )
}

export function Replay({
  data: initial,
  index,
  play,
}: {
  data: Archive
  index: number
  play: (island: Island) => void
}) {
  const { data } = useReplay(initial.id, initial)
  const game = data!
  const { seats, steps, colors: palette } = game
  const last = steps.length - 1
  const [i, setIndex] = useState(index)
  const [pick, select] = useState(0)
  const step = steps[i]
  const jump = (next: number) => {
    setIndex(next)
    select(0)
  }
  const log: [number, string][] = steps
    .slice(1, i + 1)
    .map((s, j) => [steps[j].current_player, s.event])
  const roll = step.dice_roll ? { total: step.dice_roll, rev: i, gains: [] } : null
  const state = { ...step, seats, rev: i, log, colors: palette, player: null, roll }
  return (
    <main className="game replay">
      <section className="playfield" aria-label="Replay board">
        <div className="turn" role="status">
          <strong>
            Replay · {step.turn ? 'Turn ' + step.turn : 'Setup'} ·{' '}
            {i === last ? winner(game) : names[palette[step.current_player]] + ' to play'}
          </strong>
          <p>
            {i
              ? names[palette[steps[i - 1].current_player]] + ' ' + step.event
              : 'Island ready. Setup begins.'}
          </p>
        </div>
        <Board board={game.board} state={state} hints={step.coach?.candidates} selected={pick} />
        <div className="scrub">
          <button
            className="glass"
            aria-label="Previous move"
            disabled={!i}
            onClick={() => jump(i - 1)}
          >
            <ChevronLeft />
          </button>
          <label>
            Move {i} of {last}
            <input
              type="range"
              min="0"
              max={last}
              value={i}
              aria-label="Replay move"
              onChange={(e) => jump(+e.target.value)}
            />
          </label>
          <button
            className="glass"
            aria-label="Next move"
            disabled={i === last}
            onClick={() => jump(i + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      </section>
      <aside className="right">
        <Coach
          advice={step.coach ?? undefined}
          selected={pick}
          select={select}
          message={
            i === last
              ? 'Game complete. Choose a moment to review.'
              : step.phase === 'DISCARD'
                ? 'Discard choices stay private. Keep cards for your next build.'
                : game.pending
                  ? 'Reviewing this game…'
                  : 'No advice saved for this move.'
          }
        />
        <div className="panel">
          <Chart game={game} index={i} jump={jump} />
          <div className="flex flex-wrap gap-3 items-center">
            {reusable(game.seed) && (
              <button
                className="secondary grow"
                onClick={() => play({ seed: game.seed, touch: !game.separate_red, map: game.island })}
              >
                <Map size={16} />
                Play this island
              </button>
            )}
            <Export id={game.id} />
          </div>
        </div>
      </aside>
      <aside className="left">
        <div className="panel">
          <h3>Scoreboard</h3>
          {seats.map((_, p) => (
            <div key={p} className="flex items-center gap-2 mt-3">
              <i className="dot" style={{ background: colors[palette[p]] }} />
              {names[palette[p]]}
              <strong className="ml-auto">
                {(i === last ? game.scores : step.visible_vp)[p]} VP
              </strong>
            </div>
          ))}
        </div>
        <Journal s={state} />
      </aside>
    </main>
  )
}
