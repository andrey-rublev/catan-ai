import { useEffect, useRef, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  Eraser,
  Shuffle,
  Sparkles,
} from 'lucide-react'
import { Board } from './Board'
import { ResourceIcon } from './ResourceIcon'
import { ModeSwitch, SetupCamera } from './TableSensors'
import type { BoardData, Move } from './types'
import {
  call,
  cardNames,
  kinds,
  paints,
  type Island,
  type Key,
  type PhotoIsland,
  type Position,
  type Ready,
  type Shot,
  type Start,
} from './tableApi'

const lands = [...kinds, 'desert']
const usualLand = [4, 3, 4, 4, 3, 1]
const tokens = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]
const ports = [...kinds, 'any']
const same = [0, 1, 2, 3]
export const palette = (colors: string[]) =>
  Object.fromEntries(
    colors.map((c, i) => ['--player' + i, paints[c]]),
  ) as React.CSSProperties

export function Stepper({
  label,
  value,
  change,
  max = 19,
}: {
  label: React.ReactNode
  value: number
  change: (n: number) => void
  max?: number
}) {
  const name = typeof label === 'string' ? label : undefined
  return (
    <div className="stepper" role="group" aria-label={name}>
      <span>{label}</span>
      <button
        type="button"
        aria-label={'Less ' + (name ?? '')}
        disabled={value <= 0}
        onClick={() => change(value - 1)}
      >
        −
      </button>
      <b aria-live="polite">{value}</b>
      <button
        type="button"
        aria-label={'More ' + (name ?? '')}
        disabled={value >= max}
        onClick={() => change(value + 1)}
      >
        +
      </button>
    </div>
  )
}

/** Five steppers, one for each resource. */
export function Cards({
  value,
  change,
  max,
}: {
  value: number[]
  change: (cards: number[]) => void
  max?: number[]
}) {
  return (
    <div className="card-steps">
      {kinds.map((name, r) => (
        <div
          key={name}
          className={'card-step r' + r}
          role="group"
          aria-label={name}
        >
          <span>
            <ResourceIcon id={r} size={18} />
            <b aria-live="polite">{value[r]}</b>
          </span>
          <button
            type="button"
            aria-label={'More ' + name}
            disabled={value[r] >= (max?.[r] ?? 19)}
            onClick={() => change(value.with(r, value[r] + 1))}
          >
            +
          </button>
          <button
            type="button"
            aria-label={'Less ' + name}
            disabled={!value[r]}
            onClick={() => change(value.with(r, value[r] - 1))}
          >
            −
          </button>
        </div>
      ))}
    </div>
  )
}

type Pieces = Pick<Position, 'owners' | 'buildings' | 'roads' | 'robber'>
const bare = (robber = 0): Pieces => ({
  owners: Array(54).fill(-1),
  buildings: Array(54).fill(0),
  roads: Array(72).fill(-1),
  robber,
})
type Layer = 'land' | 'number' | 'harbor'
type Piece = 'settlement' | 'city' | 'road' | 'robber' | 'erase'

export function TableSetup({
  ready,
  done,
  back,
}: {
  ready: Ready | null
  /** ``camera`` keeps the camera on for the game. */
  done: (key: Key, shot: Shot, camera: boolean) => void
  back?: () => void
}) {
  const [frame, setFrame] = useState<BoardData>()
  const [island, setIsland] = useState<Island>()
  const [step, setStep] = useState(0)
  const [layer, setLayer] = useState<Layer>('land')
  const [land, setLand] = useState(0)
  const [number, setNumber] = useState(6)
  const [port, setPort] = useState(5)
  const [doubts, setDoubts] = useState<number[]>([])
  const [names, setNames] = useState([
    'Player 1',
    'Player 2',
    'Player 3',
    'Player 4',
  ])
  const [colors, setColors] = useState(['red', 'blue', 'white', 'orange'])
  const [count, setCount] = useState(4)
  const [me, setMe] = useState(0)
  const [running, setRunning] = useState(false)
  const [pieces, setPieces] = useState(() => bare())
  const [found, setFound] = useState<PhotoIsland['pieces']>(null)
  const [seat, setSeat] = useState(0)
  const [piece, setPiece] = useState<Piece>('settlement')
  const [hand, setHand] = useState([0, 0, 0, 0, 0])
  const [counts, setCounts] = useState([0, 0, 0, 0])
  const [devs, setDevs] = useState([0, 0, 0, 0])
  const [mine, setMine] = useState([0, 0, 0, 0, 0])
  const [knights, setKnights] = useState([0, 0, 0, 0])
  const [turn, setTurn] = useState(0)
  const [rolled, setRolled] = useState(false)
  const [road, setRoad] = useState(-1)
  const [army, setArmy] = useState(-1)
  const [warnings, setWarnings] = useState<string[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [auto, setAuto] = useState(true)
  const [agreed, setAgreed] = useState(false)
  const [live, setLive] = useState(false)
  const [filmed, setFilmed] = useState(false)
  const reading = useRef(0) // The photo being read. Manual drops it, so that it cannot overwrite what people tap in.
  const top = useRef<HTMLHeadingElement>(null)
  const file = useRef<HTMLInputElement>(null)

  async function example() {
    const data: BoardData = await fetch(
      '/api/board?seed=' + Math.floor(Math.random() * 1e9),
    ).then((r) => r.json())
    setFrame(data)
    setIsland({
      resources: data.resources,
      numbers: data.numbers,
      harbors: data.harbors,
      harbor_edges: data.harbor_edges,
    })
    setPieces(bare(data.resources.indexOf(-1)))
    setDoubts([])
  }
  useEffect(() => {
    example().catch(() =>
      setError(
        'Tidehold does not answer. Is it still running on the computer?',
      ),
    )
  }, [])
  // Unusual counts are allowed, because sets differ. Say so while the island is being entered.
  useEffect(() => {
    if (!island) return
    const timer = setTimeout(
      () =>
        call<{ warnings: string[] }>('/check-island', undefined, island)
          .then((r) => setWarnings(r.warnings))
          .catch((e) => setWarnings([e.message])),
      300,
    )
    return () => clearTimeout(timer)
  }, [island])

  if (!frame || !island)
    return (
      <p className="table-wait" role={error ? 'alert' : 'status'}>
        {error || 'Laying out the island…'}
      </p>
    )

  const board: BoardData = { ...frame, ...island }
  const players = names.slice(0, count)
  const seats = colors.slice(0, count)

  function go(next: number) {
    setError('')
    setStep(next)
    top.current?.focus()
    window.scrollTo(0, 0)
  }
  function manual() {
    setAuto(false)
    setLive(false)
    setFilmed(false)
    reading.current++
    setBusy('')
  }
  async function readPhoto(photo: Blob, camera = false) {
    const mine = ++reading.current
    setBusy('Reading the photo…')
    setError('')
    try {
      const seen = await call<PhotoIsland>('/photo', undefined, photo)
      if (reading.current !== mine) return
      setLive(false)
      setFilmed(camera)
      setIsland({
        resources: seen.resources,
        numbers: seen.numbers,
        harbors: seen.harbors,
        harbor_edges: seen.harbor_edges,
      })
      setDoubts(seen.doubt_tiles)
      setPieces(bare(seen.robber))
      setFound(seen.pieces)
      if (seen.pieces && seen.colors.length > 1) {
        const known = seen.colors.map(([c]) => c).slice(0, 4)
        setColors(
          [
            ...known,
            ...Object.keys(paints).filter((c) => !known.includes(c)),
          ].slice(0, 4),
        )
        setCount(Math.max(2, known.length))
        const { owners, buildings, roads } = seen.pieces
        setPieces({ owners, buildings, roads, robber: seen.robber })
        setRunning(true)
      }
    } catch (e) {
      if (reading.current !== mine) return
      setError((e as Error).message)
    }
    setBusy('')
  }

  // ---- What a tap on the island does --------------------------------------------------------------------------
  let moves: Move[] = []
  if (step === 0 && layer !== 'harbor')
    moves = board.tile_xy.map((_, a) => ({
      id: a,
      kind: 'PAINT_TILE',
      a,
      b: -1,
      label:
        layer === 'land'
          ? 'change to ' + lands[land]
          : 'put ' + number + ' here',
    }))
  else if (step === 0)
    moves = frame.edge_vertices.flatMap(([u, v], a) =>
      frame.vertex_tiles[u].filter((t) => frame.vertex_tiles[v].includes(t))
        .length === 1
        ? [
            {
              id: a,
              kind: 'BUILD_ROAD',
              a,
              b: -1,
              label: island.harbor_edges.includes(a)
                ? 'Change harbor'
                : 'Add harbor',
            },
          ]
        : [],
    )
  else if (step === 2 && running) {
    if (piece === 'robber')
      moves = board.tile_xy.map((_, a) => ({
        id: a,
        kind: 'MOVE_ROBBER',
        a,
        b: -1,
        label: '',
      }))
    if (piece === 'road' || piece === 'erase')
      moves = pieces.roads.flatMap((o, a) =>
        o >= 0 === (piece === 'erase')
          ? [
              {
                id: a,
                kind: 'BUILD_ROAD',
                a,
                b: -1,
                label: piece === 'erase' ? 'Remove road' : 'Road here',
              },
            ]
          : [],
      )
    if (piece === 'settlement' || piece === 'city' || piece === 'erase')
      moves = moves.concat(
        pieces.owners.flatMap((o, a) =>
          o >= 0 === (piece === 'erase')
            ? [
                {
                  id: 100 + a,
                  kind: 'BUILD_SETTLEMENT',
                  a,
                  b: -1,
                  label:
                    piece === 'erase' ? 'Remove building' : piece + ' here',
                },
              ]
            : [],
        ),
      )
  }
  function choose([m]: Move[]) {
    if (!island) return
    if (step === 0 && layer === 'land') {
      const desert = land === 5
      setIsland({
        ...island,
        resources: island.resources.with(m.a, desert ? -1 : land),
        numbers: island.numbers.with(
          m.a,
          desert ? 0 : island.numbers[m.a] || 6,
        ),
      })
      if (desert) setPieces({ ...pieces, robber: m.a })
      setDoubts(doubts.filter((t) => t !== m.a))
    } else if (step === 0 && layer === 'number') {
      if (island.resources[m.a] < 0)
        return setError('The desert has no number.')
      setError('')
      setIsland({ ...island, numbers: island.numbers.with(m.a, number) })
      setDoubts(doubts.filter((t) => t !== m.a))
    } else if (step === 0) {
      const at = island.harbor_edges.indexOf(m.a)
      const drop = at >= 0 && island.harbors[at] === port
      const rest = (list: number[]) => list.filter((_, i) => i !== at)
      setIsland({
        ...island,
        harbor_edges: drop
          ? rest(island.harbor_edges)
          : [
              ...(at >= 0 ? rest(island.harbor_edges) : island.harbor_edges),
              m.a,
            ],
        harbors: drop
          ? rest(island.harbors)
          : [...(at >= 0 ? rest(island.harbors) : island.harbors), port],
      })
    } else if (m.kind === 'MOVE_ROBBER') setPieces({ ...pieces, robber: m.a })
    else if (m.kind === 'BUILD_ROAD')
      setPieces({
        ...pieces,
        roads: pieces.roads.with(m.a, piece === 'erase' ? -1 : seat),
      })
    else
      setPieces({
        ...pieces,
        owners: pieces.owners.with(m.a, piece === 'erase' ? -1 : seat),
        buildings: pieces.buildings.with(
          m.a,
          piece === 'erase' ? 0 : piece === 'city' ? 2 : 1,
        ),
      })
  }

  async function start() {
    if (!island) return
    setBusy('Opening the table…')
    setError('')
    const body: Start = {
      island,
      players,
      colors: seats,
      me,
      position: running
        ? {
            ...pieces,
            counts: counts.slice(0, count).with(
              me,
              hand.reduce((a, b) => a + b, 0),
            ),
            hand,
            dev_counts: devs.slice(0, count).with(
              me,
              mine.reduce((a, b) => a + b, 0),
            ),
            dev_cards: mine,
            knights: knights.slice(0, count),
            longest_road: road < 0 || road >= count ? null : road,
            largest_army: army < 0 || army >= count ? null : army,
            turn_player: turn,
            rolled,
          }
        : null,
    }
    try {
      const shot = await call<Shot & { token: string }>('', undefined, {
        start: body,
      })
      const key = { id: shot.id, token: shot.token }
      const camera = auto && filmed && agreed
      done(
        key,
        agreed
          ? await call<Shot>(`/${key.id}/mode`, key, { auto: camera, agreed })
          : shot,
        camera,
      )
    } catch (e) {
      setError((e as Error).message)
      setBusy('')
    }
  }

  const left = (have: number, want: number) =>
    want - have > 0
      ? want - have + ' left'
      : want === have
        ? 'done'
        : have - want + ' extra'
  const steps = ['Island', 'Players', running ? 'Position' : 'Start']
  return (
    <div className="table-setup" style={palette(seats)}>
      <section className="map" aria-label="Island">
        <Board
          board={board}
          state={{
            player: null,
            people: players,
            seats: players,
            colors: same,
            roll: null,
            ...(step === 2 && running ? pieces : bare(pieces.robber)),
          }}
          moves={moves}
          choose={choose}
        />
        {step === 0 && doubts.length > 0 && (
          <p className="glass doubt" role="status">
            Please check tile {doubts.map((t) => t + 1).join(', ')}. I am not
            sure about {doubts.length > 1 ? 'them' : 'it'}.{' '}
            <button onClick={() => setDoubts([])}>They are right</button>
          </p>
        )}
      </section>
      <section className="paper setup" aria-label="Table setup">
        <ol className="steps">
          {steps.map((s, i) => (
            <li key={s} aria-current={i === step ? 'step' : undefined}>
              {s}
            </li>
          ))}
        </ol>
        {step === 0 && (
          <>
            <h1 ref={top} tabIndex={-1}>
              Copy your island
            </h1>
            <ModeSwitch
              auto={auto && !!ready?.camera}
              manual={manual}
              automatic={() =>
                ready?.camera
                  ? setAuto(true)
                  : setError(
                      'Reading photos needs OpenCV on this computer. Tap the island to enter it by hand.',
                    )
              }
            />
            {auto && ready?.camera && (
              <SetupCamera
                agreed={agreed}
                setAgreed={setAgreed}
                busy={!!busy}
                on={live}
                setOn={setLive}
                read={(picture) => void readPhoto(picture, true)}
                setError={setError}
              />
            )}
            <div className="photo-row">
              {auto && ready?.camera && (
                <button
                  className="secondary"
                  disabled={!!busy}
                  onClick={() => file.current?.click()}
                >
                  <Camera size={18} /> Read a photo
                </button>
              )}
              <button className="secondary" onClick={() => void example()}>
                <Shuffle size={18} /> Another layout
              </button>
              <input
                ref={file}
                type="file"
                accept="image/*"
                capture="environment"
                className="sr-only"
                tabIndex={-1}
                aria-label="Photo of the island"
                onChange={(e) => {
                  const photo = e.target.files?.[0]
                  e.target.value = ''
                  if (photo) void readPhoto(photo)
                }}
              />
            </div>
            <small>
              {ready && !ready.camera
                ? 'Reading photos needs OpenCV on this computer. Tap the island to enter it by hand.'
                : auto
                  ? 'Photos are read on this computer and not kept. Take one from above with the whole island in it, then tap anything that is wrong.'
                  : 'Choose a land, number or harbor and tap the island.'}
            </small>
            <div className="tabs" role="group" aria-label="What to change">
              {(['land', 'number', 'harbor'] as Layer[]).map((l) => (
                <button
                  key={l}
                  aria-pressed={layer === l}
                  onClick={() => setLayer(l)}
                >
                  {{ land: 'Land', number: 'Numbers', harbor: 'Harbors' }[l]}
                </button>
              ))}
            </div>
            <div
              className="brushes"
              role="group"
              aria-label="Choose, then tap the island"
            >
              {layer === 'land' &&
                lands.map((name, i) => {
                  const have = island.resources.filter(
                    (r) => (r < 0 ? 5 : r) === i,
                  ).length
                  return (
                    <button
                      key={name}
                      className={'brush ' + (i < 5 ? 'r' + i : 'sand')}
                      aria-pressed={land === i}
                      onClick={() => setLand(i)}
                    >
                      {i < 5 && <ResourceIcon id={i} size={18} />}
                      <span>{name}</span>
                      <small>{left(have, usualLand[i])}</small>
                    </button>
                  )
                })}
              {layer === 'number' &&
                tokens.map((n) => (
                  <button
                    key={n}
                    className={
                      'brush token' + (n === 6 || n === 8 ? ' hot' : '')
                    }
                    aria-pressed={number === n}
                    onClick={() => setNumber(n)}
                  >
                    <b>{n}</b>
                    <small>
                      {left(
                        island.numbers.filter((x) => x === n).length,
                        n === 2 || n === 12 ? 1 : 2,
                      )}
                    </small>
                  </button>
                ))}
              {layer === 'harbor' &&
                ports.map((name, i) => (
                  <button
                    key={name}
                    className={'brush ' + (i < 5 ? 'r' + i : 'sand')}
                    aria-pressed={port === i}
                    onClick={() => setPort(i)}
                  >
                    {i < 5 && <ResourceIcon id={i} size={18} />}
                    <span>{name}</span>
                    <small>
                      {left(
                        island.harbors.filter((h) => h === i).length,
                        i === 5 ? 4 : 1,
                      )}
                    </small>
                  </button>
                ))}
            </div>
            {layer === 'harbor' && (
              <small>
                Tap a stretch of coast to add the harbor. Tap again to remove
                it.
              </small>
            )}
            {warnings.length > 0 && (
              <p className="check" role="status">
                <b>Compared with the usual set:</b> {warnings.join(', ')}. That
                is fine if yours is different.
              </p>
            )}
          </>
        )}
        {step === 1 && (
          <>
            <h1 ref={top} tabIndex={-1}>
              Who is playing?
            </h1>
            <div className="count" role="group" aria-label="Players">
              {[2, 3, 4].map((n) => (
                <button
                  key={n}
                  aria-pressed={count === n}
                  onClick={() => (
                    setCount(n),
                    setMe(Math.min(me, n - 1)),
                    setTurn(0)
                  )}
                >
                  {n}
                </button>
              ))}
            </div>
            <small>In turn order, the first player at the top.</small>
            <ul className="people">
              {players.map((name, i) => (
                <li key={i}>
                  <label
                    className="swatch"
                    style={{ background: paints[colors[i]] }}
                  >
                    <span className="sr-only">{'Piece color of ' + name}</span>
                    <select
                      value={colors[i]}
                      onChange={(e) => {
                        const other = colors.indexOf(e.target.value)
                        const next = colors.with(i, e.target.value)
                        setColors(
                          other >= 0 ? next.with(other, colors[i]) : next,
                        )
                        if (other >= 0 && other < count) {
                          // Pieces already on the island keep their color, so they change hands.
                          const swap = (o: number) =>
                            o === i ? other : o === other ? i : o
                          setPieces({
                            ...pieces,
                            owners: pieces.owners.map(swap),
                            roads: pieces.roads.map(swap),
                          })
                        }
                      }}
                    >
                      {Object.keys(paints).map((c) => (
                        <option key={c}>{c}</option>
                      ))}
                    </select>
                  </label>
                  <input
                    className="entry"
                    aria-label={'Name of player ' + (i + 1)}
                    maxLength={20}
                    value={name}
                    onFocus={(e) => e.target.select()}
                    onChange={(e) => setNames(names.with(i, e.target.value))}
                  />
                  <label className="mine">
                    <input
                      type="radio"
                      name="me"
                      checked={me === i}
                      onChange={() => setMe(i)}
                    />
                    Advise
                  </label>
                </li>
              ))}
            </ul>
            <small>
              Tidehold helps one player and only ever needs that player’s cards.
              {count < 4 &&
                ' Expert only plays four-player tables. Smaller ones get the Medium advisor, without win chances.'}
            </small>
          </>
        )}
        {step === 2 && (
          <>
            <h1 ref={top} tabIndex={-1}>
              Where are you?
            </h1>
            <div className="tabs" role="group" aria-label="Starting point">
              <button aria-pressed={!running} onClick={() => setRunning(false)}>
                New game
              </button>
              <button aria-pressed={running} onClick={() => setRunning(true)}>
                Already playing
              </button>
            </div>
            {!running && (
              <p>
                {players[0]} places the first settlement. Follow the game from
                there.
              </p>
            )}
            {running && (
              <>
                {found && (
                  <small>
                    I placed the pieces I saw in the photo. Please check them.
                  </small>
                )}
                <div className="who" role="group" aria-label="Whose piece">
                  {players.map((p, i) => (
                    <button
                      key={i}
                      aria-pressed={seat === i}
                      onClick={() => setSeat(i)}
                    >
                      <i
                        className="dot"
                        style={{ background: paints[colors[i]] }}
                      />
                      {p}
                    </button>
                  ))}
                </div>
                <div
                  className="brushes"
                  role="group"
                  aria-label="Choose, then tap the island"
                >
                  {(
                    ['settlement', 'city', 'road', 'robber', 'erase'] as Piece[]
                  ).map((p) => (
                    <button
                      key={p}
                      className="brush plain"
                      aria-pressed={piece === p}
                      onClick={() => setPiece(p)}
                    >
                      {p === 'erase' && <Eraser size={18} />}
                      <span>{p}</span>
                    </button>
                  ))}
                </div>
                <h2>{players[me]}’s cards</h2>
                <Cards value={hand} change={setHand} />
                <details>
                  <summary>Development cards</summary>
                  {cardNames.map((c, i) => (
                    <Stepper
                      key={c}
                      label={c}
                      value={mine[i]}
                      max={14}
                      change={(n) => setMine(mine.with(i, n))}
                    />
                  ))}
                </details>
                <h2>What everyone can see</h2>
                {players.map((p, i) => (
                  <fieldset key={i} className="seen">
                    <legend>{p}</legend>
                    {i !== me && (
                      <>
                        <Stepper
                          label="Cards in hand"
                          value={counts[i]}
                          max={60}
                          change={(n) => setCounts(counts.with(i, n))}
                        />
                        <Stepper
                          label="Development cards"
                          value={devs[i]}
                          max={25}
                          change={(n) => setDevs(devs.with(i, n))}
                        />
                      </>
                    )}
                    <Stepper
                      label="Knights played"
                      value={knights[i]}
                      max={14}
                      change={(n) => setKnights(knights.with(i, n))}
                    />
                  </fieldset>
                ))}
                <label>
                  Whose turn is it?
                  <select
                    className="entry"
                    value={turn}
                    onChange={(e) => setTurn(+e.target.value)}
                  >
                    {players.map((p, i) => (
                      <option key={i} value={i}>
                        {p}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="mine">
                  <input
                    type="checkbox"
                    checked={rolled}
                    onChange={(e) => setRolled(e.target.checked)}
                  />{' '}
                  The dice were already rolled this turn
                </label>
                {(
                  [
                    ['Longest road', road, setRoad],
                    ['Largest army', army, setArmy],
                  ] as const
                ).map(([title, value, set]) => (
                  <label key={title}>
                    {title}
                    <select
                      className="entry"
                      value={value}
                      onChange={(e) => set(+e.target.value)}
                    >
                      <option value={-1}>Nobody, or work it out</option>
                      {players.map((p, i) => (
                        <option key={i} value={i}>
                          {p}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </>
            )}
          </>
        )}
        {busy && <p role="status">{busy}</p>}
        {error && (
          <p role="alert" className="table-error">
            {error}
          </p>
        )}
        <div className="step-buttons">
          {(step > 0 || back) && (
            <button
              className="secondary"
              onClick={() => (step ? go(step - 1) : back?.())}
            >
              <ArrowLeft size={18} /> Back
            </button>
          )}
          {step < 2 ? (
            <button className="primary" onClick={() => go(step + 1)}>
              {step ? 'Starting point' : 'The island is right'} <ArrowRight />
            </button>
          ) : (
            <button
              className="primary"
              disabled={!!busy}
              onClick={() => void start()}
            >
              Follow this game <Sparkles />
            </button>
          )}
        </div>
      </section>
    </div>
  )
}
