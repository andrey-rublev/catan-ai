import { ResourceIcon } from './ResourceIcon'
import { ChevronLeft, ChevronRight, Scan } from 'lucide-react'
import { useBoardZoom } from './useBoardZoom'
import { useState } from 'react'
import { Artwork } from './Artwork'
import { colors, label, resources, type BoardData, type Frame, type Move, type XY } from './types'

export const point = ([x, y]: XY): XY => [x * 32 * Math.sqrt(3), y * 32]
function Token({ n }: { n: number }) {
  const count = 6 - Math.abs(7 - n)
  const ink = n === 6 || n === 8 ? '#aa3020' : '#29323a'
  return (
    <g className="number-token" fill={ink}>
      <circle r="21" cy="2" fill="#503922" opacity=".55" />
      <circle r="20" stroke="#c08b4b" strokeWidth="1.6" fill="#fff4d4" />
      <circle r="17.7" stroke="#dfc28b" strokeWidth=".7" fill="none" />
      <text y="4.5" fontSize="23" fontWeight="950">
        {n}
      </text>
      {Array.from({ length: count }, (_, i) => (
        <circle key={i} r="1.65" cy="10.4" cx={(i - (count - 1) / 2) * 4.3} />
      ))}
    </g>
  )
}

/** On islands of other shapes a harbor can lie on a lake, so its sign points away from its own `land`. */
function Port({ a, b, r, land = [0, 0] }: { a: XY; b: XY; r: number; land?: XY }) {
  const [x, y] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
  const f = 49 / Math.hypot(x - land[0], y - land[1])
  const hx = x + (x - land[0]) * f,
    hy = y + (y - land[1]) * f
  const name = r === 5 ? 'Any resource' : resources[r]
  const ratio = r === 5 ? '3:1' : '2:1'
  return (
    <g role="img" aria-label={name + ' harbor ' + ratio}>
      <title>
        {name} harbor · {ratio}
      </title>
      <path
        d={`M${a} L${hx} ${hy} L${b}`}
        stroke="#f5dfad"
        strokeWidth="3"
        strokeDasharray="5 3"
        fill="none"
      />
      <g transform={`translate(${hx} ${hy})`}>
        <rect
          x="-30"
          y="-14"
          width="60"
          height="28"
          rx="14"
          fill="#113850"
          stroke="#8fcfc9"
          strokeWidth="1.6"
        />
        {r === 5 ? (
          <g stroke="#e1f4df" strokeWidth="2" fill="none" transform="translate(-14 0)">
            <circle cy="-6" r="2.3" />
            <path d="M0-4V8M-5-1H5M-8 2Q0 14 8 2M-8 6V2H-5M8 6V2H5" />
          </g>
        ) : (
          <g transform="translate(-14 0) scale(.17)">
            <use href={'#land' + r} />
          </g>
        )}
        <text x="11" y="5.5" fontSize="17" fontWeight="850" fill="#fff6df">
          {ratio}
        </text>
      </g>
    </g>
  )
}

/** The only tile on this stretch of coast. */
const landOf = (b: BoardData, edge: number) => {
  const [u, v] = b.edge_vertices[edge]
  return b.vertex_tiles[u].find((t) => b.vertex_tiles[v].includes(t))!
}

// Move in screen coordinates so keyboard navigation follows the hex layout.
function navigate(e: React.KeyboardEvent<SVGSVGElement>) {
  const current = e.target
  if (!(current instanceof SVGGElement) || !current.matches('.target')) return
  const sites = Array.from(e.currentTarget.querySelectorAll<SVGGElement>('.target'))
  const index = sites.indexOf(current)
  const directions: Record<string, XY> = {
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
  }
  let next: SVGGElement | undefined
  if (e.key === 'Home') next = sites[0]
  else if (e.key === 'End') next = sites.at(-1)
  else if (e.key === 'PageDown') next = sites[(index + 1) % sites.length]
  else if (e.key === 'PageUp') next = sites.at(index - 1)
  else if (directions[e.key]) {
    const [dx, dy] = directions[e.key]
    const origin = current.getBoundingClientRect()
    let best = Infinity
    for (const site of sites) {
      const box = site.getBoundingClientRect()
      const x = box.left - origin.left + (box.width - origin.width) / 2
      const y = box.top - origin.top + (box.height - origin.height) / 2
      const forward = dx * x + dy * y
      const score = forward + 2 * Math.abs(dx * y - dy * x)
      if (forward > 1 && score < best) {
        best = score
        next = site
      }
    }
  } else return
  e.preventDefault()
  next?.focus()
}

// The island editor paints tiles with the same controls that move the robber.
const onTile = (m: Move) => m.kind === 'MOVE_ROBBER' || m.kind === 'PAINT_TILE'
const tileTitle = (m: Move, title: string) =>
  m.kind === 'PAINT_TILE' ? title + ', ' + m.label : 'Move robber to ' + title

type Props = {
  lesson?: string
  hints?: Move[]
  selected?: number
  board: BoardData
  state?: Pick<
    Frame,
    'player' | 'seats' | 'colors' | 'owners' | 'roads' | 'buildings' | 'robber' | 'roll'
  > & { people?: string[]; fog?: number[] }
  moves?: Move[]
  choose?: (moves: Move[]) => void
}
export function Board({
  lesson,
  board: b,
  state: s,
  moves = [],
  choose,
  hints = [],
  selected = 0,
}: Props) {
  const [focused, setFocused] = useState<number>()
  const width = Math.ceil(Math.max(...b.tile_xy.map((xy) => point(xy)[0])) + 138)
  const height = Math.ceil(Math.max(...b.tile_xy.map((xy) => point(xy)[1])) + 121)
  const zoom = useBoardZoom(width, height)
  const spots = moves.filter(
    (m, i) =>
      m.kind.startsWith('BUILD_') ||
      (onTile(m) && moves.findIndex((n) => n.a === m.a) === i),
  )
  const entry = spots.find((m) => m.id === focused) ?? spots[0]
  function cycle(step: number) {
    zoom.reset()
    const spot = spots[(spots.indexOf(entry) + step + spots.length) % spots.length]
    setFocused(spot.id)
  }
  let caption = ''
  let play: (() => void) | undefined
  function target(move: Move, title: string, fn: () => void) {
    if (entry === move) {
      caption = title
      play = fn
    }
    return {
      role: 'button',
      tabIndex: entry === move ? 0 : -1,
      'aria-label':
        title +
        (hints.some((m) => m.id === move.id)
          ? ', coach pick ' + (hints.findIndex((m) => m.id === move.id) + 1)
          : ''),
      className: 'target',
      onFocus: () => setFocused(move.id),
      onClick: (e: React.MouseEvent) => {
        if (e.detail && move.kind !== 'PAINT_TILE' && matchMedia('(max-width: 760px)').matches) setFocused(move.id)
        else fn()
      },
      onKeyDown: (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          if (!e.repeat) fn()
        }
      },
    }
  }
  const vertices = b.vertex_xy.map(point)
  const edges = b.edge_vertices.map(([u, v]) => [vertices[u], vertices[v]])
  const tiles = b.tile_xy.map(point)
  const fog = new Set(s?.fog ?? b.fog)
  const robber = s?.robber ?? b.resources.findIndex((r, t) => r < 0 && !fog.has(t))
  const [rx, ry] = tiles[robber]
  const offset = b.numbers[robber] ? 1 : 0
  const terrain = (t: number) =>
    fog.has(t)
      ? 'Hidden land'
      : b.numbers[t]
        ? resources[b.resources[t]] + ' ' + b.numbers[t]
        : 'Desert'
  const color = (p: number) => colors[s?.colors[p] ?? 0]
  return (
    <>
      <svg
        {...(s ? zoom.handlers : { viewBox: [-width, -height, 2 * width, 2 * height].join(' ') })}
        className="island"
        textAnchor="middle"
        role="group"
        aria-label="Island board"
        onClick={(e) => {
          if (!entry || !e.detail || !matchMedia('(max-width: 760px)').matches) return
          // Adjacent sites can be closer than a finger width. Resolve taps in
          // a 44px square around each centre to the closest legal spot.
          let distance = Infinity
          let nearest: SVGGElement | undefined
          for (const spot of e.currentTarget.querySelectorAll<SVGGElement>('.target')) {
            const box = spot.getBoundingClientRect()
            const dx = box.left + box.width / 2 - e.clientX
            const dy = box.top + box.height / 2 - e.clientY
            const d = Math.hypot(dx, dy)
            if (Math.abs(dx) <= 22 && Math.abs(dy) <= 22 && d < distance) {
              distance = d
              nearest = spot
            }
          }
          nearest?.focus({ preventScroll: true })
        }}
        onKeyDown={(e) => {
          if (zoom.zoomed) zoom.reset()
          navigate(e)
        }}
        onFocus={(e) => {
          if (e.target.matches(':focus-visible') && zoom.zoomed) zoom.reset()
        }}
      >
        <Artwork />
        {['#80d9cd35', '#9de8d555', '#145268', '#bb844b', '#ffe4a6'].map((fill, i) => (
          <g
            key={fill}
            fill={fill}
            stroke={fill}
            strokeWidth={[49, 30, 15, 12, 10][i]}
            transform={`translate(0 ${[0, 0, 7, 5, 0][i]})`}
          >
            {tiles.map(([x, y], j) => !fog.has(j) && <use key={j} x={x} y={y} href="#hex" />)}
          </g>
        ))}
        {tiles.map(([x, y], i) => {
          const n = fog.has(i) ? 0 : b.numbers[i],
            title = `Tile ${i + 1}, ${terrain(i)}${robber === i ? ', robber' : ''}`
          const options = moves.filter((m) => onTile(m) && m.a === i)
          return (
            <g
              key={i}
              data-tile={i}
              transform={`translate(${x} ${y})`}
              {...(options.length
                ? target(options[0], tileTitle(options[0], title), () => choose?.(options))
                : { role: 'img', 'aria-label': title })}
            >
              <title>{title}</title>
              <use
                className={fog.has(i) ? 'cloud' : 'land'}
                href={fog.has(i) ? '#cloud' : '#land' + (b.resources[i] < 0 ? 5 : b.resources[i])}
              />
              {n > 0 && <Token n={n} />}
              {n > 0 && (
                <g className="terrain-key" aria-hidden="true" pointerEvents="none">
                  <circle cy="34" r="13" fill="#0b293e" stroke="white" strokeWidth="2" />
                  <g transform="translate(-9 25)" color="white">
                    <ResourceIcon id={b.resources[i]} size={18} />
                  </g>
                </g>
              )}
              {n === s?.roll?.total && robber !== i && (
                <circle className="rolled" r="23" stroke="#fff" strokeWidth="3" fill="none" />
              )}
              {!!options.length && (
                <use
                  className="spot robber-site"
                  href="#hex"
                  transform="scale(.91)"
                  fill="transparent"
                  strokeWidth="5"
                />
              )}
            </g>
          )
        })}
        <use
          href="#pawn"
          className="robber"
          pointerEvents="none"
          style={{
            transform:
              'translate(' +
              (rx + offset * 29) +
              'px,' +
              (ry - offset * 10) +
              'px) scale(' +
              (offset ? 0.82 : 1) +
              ')',
          }}
        />
        {lesson === 'robber' && (
          <circle className="example" cx={rx + offset * 29} cy={ry - offset * 10} r="35" />
        )}
        {lesson === 'settle' && !moves.some((m) => m.kind === 'BUILD_SETTLEMENT') && (
          <circle className="example" cx={vertices[0][0]} cy={vertices[0][1]} r="23" />
        )}
        {lesson === 'road' && !moves.some((m) => m.kind === 'BUILD_ROAD') && (
          <line
            className="example"
            x1={edges[0][0][0]}
            y1={edges[0][0][1]}
            x2={edges[0][1][0]}
            y2={edges[0][1][1]}
          />
        )}
        {b.harbor_edges.map((e, i) => (
          <Port
            key={e}
            a={edges[e][0]}
            b={edges[e][1]}
            r={b.harbors[i]}
            land={b.name ? tiles[landOf(b, e)] : undefined}
          />
        ))}
        {s &&
          edges.map(([[x, y], [u, v]], i) => {
            const owner = s.roads[i],
              move = moves.find((m) => m.kind === 'BUILD_ROAD' && m.a === i)
            if (owner < 0 && !move) return null
            const [start, end] = b.edge_vertices[i]
            const near = b.vertex_tiles[start]
              .filter((t) => b.vertex_tiles[end].includes(t))
              .map(terrain)
              .join(', ')
            return (
              <g
                key={i}
                transform={`translate(${(x + u) / 2} ${(y + v) / 2}) rotate(${(Math.atan2(v - y, u - x) * 180) / Math.PI})`}
                {...(move
                  ? target(move, move.label + ', ' + near, () => choose?.([move]))
                  : {
                      role: 'img',
                      'aria-label': label(s, owner) + ' road at edge ' + (i + 1) + ', ' + near,
                    })}
              >
                <title>{near}</title>
                <rect
                  data-road={i}
                  key={owner}
                  className={move ? 'spot' : 'piece'}
                  x="-24"
                  y="-6"
                  width="48"
                  height="12"
                  rx="4"
                  fill={move ? '#12374a' : color(owner)}
                  stroke="#282233"
                  strokeWidth="3"
                />
                <rect x="-25" y="-23" width="50" height="46" fill="transparent" />
              </g>
            )
          })}
        {s &&
          vertices.map(([x, y], i) => {
            const owner = s.owners[i],
              city = s.buildings[i] === 2
            const move = moves.find(
              (m) => ['BUILD_SETTLEMENT', 'BUILD_CITY'].includes(m.kind) && m.a === i,
            )
            if (owner < 0 && !move) return null
            const port = b.harbor_edges.findIndex((edge) => b.edge_vertices[edge].includes(i))
            const near =
              b.vertex_tiles[i].map(terrain).join(', ') +
              (port < 0
                ? ''
                : ', ' +
                  (b.harbors[port] === 5 ? '3 to 1' : resources[b.harbors[port]] + ' 2 to 1') +
                  ' harbor')
            return (
              <g
                key={i}
                transform={`translate(${x} ${y})`}
                {...(move
                  ? target(move, move.label + ', ' + near, () => choose?.([move]))
                  : {
                      role: 'img',
                      'aria-label':
                        label(s, owner) +
                        (city ? ' city' : ' settlement') +
                        ' at site ' +
                        (i + 1) +
                        ', ' +
                        near,
                    })}
              >
                <title>{near}</title>
                {move && (
                  <>
                    <circle r="26" fill="transparent" />
                    <circle
                      className="spot"
                      r={owner < 0 ? 12 : 21}
                      fill="#14374e"
                      strokeWidth="3.5"
                    />
                    <path stroke="white" strokeWidth="2.6" d="M-6 0H6M0-6V6" />
                  </>
                )}
                {owner >= 0 && (
                  <path
                    data-site={i}
                    className="piece"
                    key={s.buildings[i]}
                    fill={color(owner)}
                    stroke="#292336"
                    strokeWidth="3"
                    strokeLinejoin="round"
                    d={city ? 'M-18 12V-4L-9-13 0-5V-16H15V12Z' : 'M-12 12V-3L0-14 12-3V12Z'}
                  />
                )}
              </g>
            )
          })}
        {hints.map((m, i) => {
          const road = m.kind === 'BUILD_ROAD'
          const pos = road
            ? edges[m.a].map((_, axis) => (edges[m.a][0][axis] + edges[m.a][1][axis]) / 2)
            : m.kind.startsWith('BUILD_')
              ? vertices[m.a]
              : m.kind === 'MOVE_ROBBER'
                ? tiles[m.a]
                : undefined
          if (
            !pos ||
            hints.some(
              (other, j) =>
                other.kind === m.kind &&
                other.a === m.a &&
                (j === selected || (j < i && i !== selected)) &&
                i !== j,
            )
          )
            return null
          const active = i === selected
          return (
            <g
              className="coach-pin"
              key={m.id}
              pointerEvents="none"
              transform={`translate(${pos[0]} ${pos[1]})`}
              aria-hidden="true"
            >
              <circle
                r={active ? 21 : 16}
                stroke="#102e42"
                strokeWidth="4"
                fill={active ? '#ffca65' : '#fffaf0'}
              />
              {active && <circle r="24" fill="none" stroke="white" strokeWidth="2" />}
              <text y="8" fill="#102e42" fontSize="24" fontWeight="950">
                {i + 1}
              </text>
            </g>
          )
        })}
      </svg>
      {zoom.zoomed && (
        <button
          className="glass fit-board"
          onClick={zoom.reset}
          onPointerUp={(e) => {
            if (e.pointerType === 'touch') zoom.reset()
          }}
        >
          <Scan size={18} />
          Fit board
        </button>
      )}
      {entry && (
        <div className="spot-picker" role="group" aria-label="Legal spots">
          <button disabled={spots.length < 2} aria-label="Previous spot" onClick={() => cycle(-1)}>
            <ChevronLeft />
          </button>
          <button
            className="place"
            onClick={() => {
              zoom.reset()
              play?.()
            }}
          >
            <span>{caption.split(', ')[0]}</span>
            <small>{caption.split(', ').slice(1).join(', ')}</small>
          </button>
          <button disabled={spots.length < 2} aria-label="Next spot" onClick={() => cycle(1)}>
            <ChevronRight />
          </button>
        </div>
      )}
    </>
  )
}
