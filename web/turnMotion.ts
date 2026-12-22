import { point } from './Board'
import { colors, type Frame, type XY } from './types'

function pawn(s: Frame, tile: number) {
  const [x, y] = point(s.board.tile_xy[tile])
  return s.board.numbers[tile]
    ? `translate(${x + 29}px, ${y - 10}px) scale(.82)`
    : `translate(${x}px, ${y}px) scale(1)`
}

export function animateTurn(s: Frame, duration: number): Animation[] {
  const table = document.querySelector('main.game')
  const board = table?.querySelector('.playfield')
  if (!table || !board || !Element.prototype.animate) return []
  const animations: Animation[] = []
  const query = (selector: string) => table.querySelector(selector)
  const play = (node: Element | null, frames: Keyframe[], start = 0, end = 1) => {
    if (node)
      animations.push(
        node.animate(frames, {
          duration: duration * (end - start),
          delay: duration * start,
          easing: 'ease-out',
          fill: 'backwards',
        }),
      )
  }
  const position = (selector: string): XY | undefined => {
    const box = query(selector)?.getBoundingClientRect()
    if (box?.width && box.height) return [box.x + box.width / 2, box.y + box.height / 2]
  }
  const seat = (p: number | null) =>
    p === null
      ? (position('.right .bank h3') ?? position('.open-bank') ?? position('[data-panel="Bank"]'))
      : (position(`.left [data-seat="${p}"] .stats span`) ??
        position(`[data-gain="${p}"] i`) ??
        position('.puzzle [data-panel="Players"]'))
  const flights: (() => void)[] = []
  function fly(
    from: XY | undefined,
    to: XY | undefined,
    player: number | null,
    count: number,
    resource: number | null,
    start: number,
    angle: number,
  ) {
    if (!from || !to) return
    const [x, y] = from,
      dx = to[0] - x,
      dy = to[1] - y
    const card = document.createElement('span')
    card.className = 'flight ' + (resource === null ? 'concealed' : 'r' + resource)
    card.setAttribute('aria-hidden', 'true')
    card.style.left = x + 'px'
    card.style.top = y + 'px'
    card.style.borderColor = player === null ? '#fffaf0' : colors[s.colors[player]]
    const icon = resource === null ? null : query('.symbol.r' + resource + ' svg')
    card.append(icon?.cloneNode(true) ?? '?', String(count))
    const lift = Math.max(27, Math.min(55, Math.hypot(dx, dy) * 0.24))
    flights.push(() => {
      board!.append(card)
      play(
        card,
        [
          { transform: 'scale(.55)', opacity: 0 },
          {
            transform: `translate(${angle * 9}px,-12px) rotate(${angle * 9}deg)`,
            opacity: 1,
            offset: 0.2,
          },
          {
            transform: `translate(${dx * 0.47 + angle * lift}px,${dy * 0.47 - lift + angle * 16}px) rotate(${angle * 5}deg) scale(1.12)`,
            opacity: 1,
            offset: 0.56,
          },
          {
            transform: `translate(${dx * 0.95}px,${dy * 0.95}px) scale(.86)`,
            opacity: 1,
            offset: 0.91,
          },
          { transform: `translate(${dx}px,${dy}px) scale(.42)`, opacity: 0 },
        ],
        start,
      )
      const animation = animations.at(-1)!
      animation.onfinish = animation.oncancel = () => card.remove()
    })
  }
  const events = s.events ?? []
  const split = events.length > 1 ? 0.41 : 1
  events.forEach((e, i) => {
    switch (e.kind) {
      case 'dice':
        table.querySelectorAll('.dice span').forEach((die, j) => {
          const direction = j ? 1 : -1
          play(
            die,
            [
              { transform: `rotate(${direction * 205}deg) scale(.7)`, opacity: 0.25 },
              {
                transform: `translateY(-14px) rotate(${direction * 88}deg)`,
                opacity: 1,
                offset: 0.42,
              },
              { transform: `translateY(2px) rotate(${direction * -11}deg)`, offset: 0.77 },
              { transform: 'none' },
            ],
            j * 0.05,
            split,
          )
        })
        play(query('.roll strong'), [{ opacity: 0 }, { opacity: 1 }], split * 0.7, split)
        break
      case 'production': {
        const payouts = events.filter(
          (other) => other.kind === 'production' && other.tile === e.tile,
        )
        const lane = payouts.length === 1 ? 0 : (payouts.indexOf(e) * 2) / (payouts.length - 1) - 1
        fly(
          position(`[data-tile="${e.tile}"] .number-token`),
          seat(e.player),
          e.player,
          e.count,
          e.resource,
          split + 0.025 * Math.min(i, 6),
          lane,
        )
        break
      }
      case 'trade':
        fly(seat(e.player), seat(e.partner), e.partner, e.give[1], e.give[0], 0, -1)
        fly(seat(e.partner), seat(e.player), e.player, e.take[1], e.take[0], 0.12, 1)
        break
      case 'steal':
        fly(
          seat(e.source),
          seat(e.player),
          e.player,
          e.count,
          null,
          events[0].kind === 'robber' ? split : 0,
          i % 2 ? 1 : -1,
        )
        break
      case 'robber':
        play(
          query('.robber'),
          [{ transform: pawn(s, e.origin) }, { transform: pawn(s, e.tile) }],
          0,
          split,
        )
        break
      case 'build':
        play(query(`[data-${e.piece === 'road' ? 'road' : 'site'}="${e.site}"]`), [
          {
            transform: e.piece === 'road' ? 'scaleX(.15)' : 'translateY(-25px) scale(1.35)',
            opacity: 0,
          },
          { transform: 'scale(1.16,.92)', opacity: 1, offset: 0.66 },
          { transform: 'none' },
        ])
    }
  })
  // Read all board and player positions before inserting any overlays.
  flights.forEach((start) => start())
  return animations
}
