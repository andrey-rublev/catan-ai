import { point } from './Board'
import { colors, dicePips, diceValues, label, logText, type Frame, type XY } from './types'

/** How long one move is shown at normal speed, in milliseconds. */
const DICE = 1300
const PAYOUT = 1500
const SINGLE = { build: 1050, robber: 950, trade: 1600, play: 1200, buy: 900, discard: 650 }
const EXTRA = 950
const CARDS = ['Knight', 'Road Building', 'Year of Plenty', 'Monopoly']

/** The first part of a move: the roll before its cards, the robber before the theft. */
function opening(s: Frame) {
  const first = s.events?.[0]
  if (!first) return 0
  if (first.kind === 'dice') return DICE
  return first.kind in SINGLE ? SINGLE[first.kind as keyof typeof SINGLE] : 0
}

export function moveLength(previous: Frame, s: Frame): number {
  if (s.took_back) return 0
  const events = s.events ?? []
  if (events.length) {
    const cards = events.some((e) => e.kind === 'production')
    return opening(s) + (events.length > 1 || !opening(s) ? (cards ? PAYOUT : EXTRA) : 0)
  }
  if (previous.seats[previous.current_player] === 'human' && !previous.forced) return 0
  if (previous.forced) return 1100
  const text = s.log.at(-1)?.[1] ?? ''
  if (text.startsWith('offered')) return 1000
  if (text.startsWith('accepted') || text.startsWith('withdrew')) return 600
  if (s.trade_result === 'DECLINE') return 600
  return text.startsWith('ended') ? 300 : 0
}

function caption(previous: Frame, s: Frame) {
  const seat = previous.current_player
  if (previous.forced && previous.offer)
    return 'You can’t pay for this trade, so it was declined'
  if (s.trade_result === 'DECLINE') return 'No one accepted the offer'
  const text = s.log.at(-1)?.[1]
  return text && !text.startsWith('ended') ? label(s, seat) + ' ' + logText(s, text) : ''
}

function pawn(s: Frame, tile: number): [number, number, number] {
  const [x, y] = point(s.board.tile_xy[tile])
  return s.board.numbers[tile] ? [x + 29, y - 10, 0.82] : [x, y, 1]
}

function make(className: string, text?: string) {
  const node = document.createElement('div')
  node.className = className
  node.setAttribute('aria-hidden', 'true')
  if (text !== undefined) node.textContent = text
  return node
}

// Turns of the cube that bring each face to the front.
const facing: XY[] = [
  [0, 0],
  [-90, 0],
  [0, -90],
  [0, 90],
  [90, 0],
  [0, 180],
]
const sides = [
  'rotateY(0deg)',
  'rotateX(90deg)',
  'rotateY(90deg)',
  'rotateY(-90deg)',
  'rotateX(-90deg)',
  'rotateY(180deg)',
]
function die() {
  // No opacity on the cube: that would flatten it and show the wrong face.
  const cube = make('cube')
  sides.forEach((turn, i) => {
    const face = make('face')
    face.style.transform = turn + ' translateZ(calc(var(--die) / 2))'
    for (const place of dicePips[i]) {
      const pip = make('pip')
      pip.style.gridArea = Math.floor(place / 3) + 1 + ' / ' + ((place % 3) + 1)
      face.append(pip)
    }
    cube.append(face)
  })
  return cube
}

export function animateTurn(previous: Frame, s: Frame, duration: number): Animation[] {
  const table = document.querySelector('main.game')
  const field = table?.querySelector('.playfield')
  const island = field?.querySelector('.island')?.getBoundingClientRect()
  const length = moveLength(previous, s)
  if (!table || !field || !island || !length || !Element.prototype.animate) return []
  const pace = duration / length
  const events = s.events ?? []
  const split = events.length > 1 ? opening(s) : 0
  const animations: Animation[] = []
  const query = (selector: string) => table.querySelector(selector)
  const centre = (node: Element | null): XY | undefined => {
    const box = node?.getBoundingClientRect()
    if (box?.width && box.height) return [box.x + box.width / 2, box.y + box.height / 2]
  }
  const position = (selector: string) => centre(query(selector))
  const seatNode = (p: number) =>
    [`.left [data-seat="${p}"] .stats span`, `[data-gain="${p}"] i`, '.puzzle [data-panel="Players"]']
      .map(query)
      .find(centre) ?? null
  const seat = (p: number | null) =>
    p === null
      ? (position('.right .bank h3') ?? position('.open-bank') ?? position('[data-panel="Bank"]'))
      : centre(seatNode(p))
  /** Where a card ends: its own pile in the hand you can see, otherwise the player's row. */
  const pile = (p: number, resource: number) => {
    const own = p === s.player ? query(`.right .hand .stock > :nth-child(${resource + 1}) b`) : null
    return centre(own) ? own : seatNode(p)
  }

  // Milliseconds at normal speed. Pieces on the board return to their own look, overlays keep the last frame.
  function play(
    node: Element | null | undefined,
    frames: Keyframe[],
    start: number,
    end: number,
    easing = 'ease-out',
  ) {
    if (!node) return
    const animation = node.animate(frames, {
      delay: start * pace,
      duration: Math.max(1, (end - start) * pace),
      easing,
      fill: overlays.has(node) ? 'both' : 'backwards',
    })
    animations.push(animation)
    return animation
  }
  const overlays = new Set<Element>()
  const insert: (() => void)[] = []
  /** Show an overlay from start to end. Read positions first: nothing is inserted until they all are. */
  function show(node: HTMLElement, at: XY | undefined, start: number, end: number, move: () => void) {
    if (at) {
      node.style.left = at[0] + 'px'
      node.style.top = at[1] + 'px'
    }
    overlays.add(node)
    node.querySelectorAll('*').forEach((child) => overlays.add(child))
    insert.push(() => {
      field!.append(node)
      const life = play(node, [{ visibility: 'visible' }, { visibility: 'visible' }], start, end)
      if (life) life.onfinish = life.oncancel = () => node.remove()
      move()
    })
  }

  function card(resource: number | null, count: number, player: number | null) {
    const node = make('flight ' + (resource === null ? 'concealed' : 'r' + resource))
    const icon = resource === null ? null : query('.symbol.r' + resource + ' svg')
    node.append(icon?.cloneNode(true) ?? '?')
    if (count > 1) node.append(make('amount', '×' + count))
    node.style.borderColor = player === null ? '#fffaf0' : colors[s.colors[player]]
    return node
  }
  /** A card rises where it comes from, waits long enough to be read, then flies to its owner. */
  function fly(
    from: XY | undefined,
    target: Element | null | undefined,
    to: XY | undefined,
    node: HTMLElement,
    start: number,
    end: number,
    shift = 0,
    gain = 0,
  ) {
    if (!from || !to) return
    const [dx, dy] = [to[0] - from[0], to[1] - from[1]]
    const lift = Math.max(40, Math.min(110, Math.hypot(dx, dy) * 0.25))
    const x = shift * 58
    // Players sit in one column, so a straight flight between two of them would be hidden behind the rows.
    const bow = Math.abs(dx) < 80 ? Math.min(170, innerWidth * 0.2) : 0
    show(node, from, start, end, () => {
      play(
        node,
        [
          { transform: 'translate(-50%,-50%) scale(.2)', opacity: 0 },
          { transform: `translate(calc(-50% + ${x}px),calc(-50% - 34px)) scale(1.12)`, opacity: 1, offset: 0.16 },
          { transform: `translate(calc(-50% + ${x}px),calc(-50% - 30px)) scale(1)`, opacity: 1, offset: 0.48, easing: 'ease-in-out' },
          { transform: `translate(calc(-50% + ${dx * 0.5 + bow}px),calc(-50% + ${dy * 0.5 - lift}px)) scale(.86)`, opacity: 1, offset: 0.75 },
          { transform: `translate(calc(-50% + ${dx}px),calc(-50% + ${dy}px)) scale(.4)`, opacity: 0.9 },
        ],
        start,
        end,
        'linear',
      )
    })
    if (!target) return
    play(
      target,
      [{ transform: 'none' }, { transform: 'scale(1.5)', offset: 0.35 }, { transform: 'none' }],
      end - 60,
      end + 260,
    )
    if (gain) {
      const tag = make('gain-tag', '+' + gain)
      show(tag, to, end - 60, end + 420, () =>
        play(
          tag,
          [
            { transform: 'translate(-50%,-50%) scale(.5)', opacity: 0 },
            { transform: 'translate(-50%,-130%) scale(1.15)', opacity: 1, offset: 0.35 },
            { transform: 'translate(-50%,-170%)', opacity: 0 },
          ],
          end - 60,
          end + 420,
        ),
      )
    }
  }
  /** Draws the eye to a place before something happens there, then spreads out when it does. */
  function ring(at: XY | undefined, colour: string, start: number, hit: number, end: number) {
    if (!at) return
    const node = make('ring')
    node.style.borderColor = colour
    show(node, at, start, end, () => {
      const middle = 'translate(-50%,-50%) '
      const offset = (hit - start) / (end - start)
      play(
        node,
        [
          { transform: middle + 'scale(3.4)', opacity: 0 },
          { transform: middle + 'scale(1)', opacity: 1, offset: offset * 0.6 },
          { transform: middle + 'scale(.9)', opacity: 1, offset },
          { transform: middle + 'scale(2.3)', opacity: 0 },
        ],
        start,
        end,
      )
    })
  }

  const middle: XY = [island.x + island.width / 2, island.y + island.height / 2]
  const actor = previous.current_player
  const colour = colors[s.colors[actor]]
  const human = previous.seats[actor] === 'human'
  const words = human && !previous.forced && events[0]?.kind !== 'dice' ? '' : caption(previous, s)
  if (words) {
    const node = make('move-caption')
    const dot = make('dot')
    dot.style.background = colour
    node.append(dot, make('words', words))
    // The dice tell the number first.
    const start = events[0]?.kind === 'dice' ? 640 : 0
    show(node, [middle[0], island.y + 8], start, length, () =>
      play(
        node,
        [
          { transform: 'translate(-50%,-14px)', opacity: 0 },
          { transform: 'translate(-50%,0)', opacity: 1, offset: 0.12 },
          { transform: 'translate(-50%,0)', opacity: 1, offset: 0.9 },
          { transform: 'translate(-50%,0)', opacity: 0 },
        ],
        start,
        length,
      ),
    )
  }

  const payouts = events.filter((e) => e.kind === 'production' || e.kind === 'gain')
  events.forEach((e) => {
    switch (e.kind) {
      case 'dice': {
        const stage = make('dice-stage')
        const cubes = [die(), die()]
        const total = make('total' + (e.total === 7 ? ' seven' : ''), String(e.total))
        const row = make('cubes')
        row.append(...cubes)
        stage.append(row, total)
        stage.style.setProperty('--die', Math.max(52, Math.min(92, island.width * 0.13)) + 'px')
        const end = position('.result')
        const values = s.roll ? diceValues(s.roll) : [1, 1]
        show(stage, middle, 0, DICE, () => {
          cubes.forEach((cube, j) => {
            const [x, y] = facing[values[j] - 1]
            const way = j ? 1 : -1
            play(
              cube,
              [
                { transform: `translate3d(${way * 190}px,-150px,0) rotateX(${x + 540}deg) rotateY(${y - way * 450}deg)` },
                { transform: `translate3d(${way * 12}px,0,0) rotateX(${x + 90}deg) rotateY(${y - way * 60}deg)`, offset: 0.62 },
                { transform: `translate3d(${way * 3}px,-20px,0) rotateX(${x + 22}deg) rotateY(${y - way * 10}deg)`, offset: 0.8 },
                { transform: `translate3d(0,0,0) rotateX(${x}deg) rotateY(${y}deg)` },
              ],
              j * 60,
              620 + j * 60,
              'linear',
            )
          })
          play(
            total,
            [
              { transform: 'scale(.3)', opacity: 0 },
              { transform: 'scale(1.25)', opacity: 1, offset: 0.55 },
              { transform: 'none', opacity: 1 },
            ],
            600,
            860,
          )
          const down = end ? end[1] - middle[1] : 160
          play(
            stage,
            [
              { transform: 'translate(-50%,-50%)', opacity: 0 },
              { transform: 'translate(-50%,-50%)', opacity: 1, offset: 0.1 },
              { transform: 'translate(-50%,-50%)', opacity: 1, offset: 0.85, easing: 'ease-in' },
              { transform: `translate(-50%,calc(-50% + ${down}px)) scale(.28)`, opacity: 0 },
            ],
            0,
            DICE,
            'linear',
          )
        })
        // The rest of the table keeps the number to itself until the dice have shown it.
        table.querySelectorAll('.roll').forEach((node) =>
          play(node, [{ opacity: 0 }, { opacity: 1 }], DICE - 120, DICE),
        )
        table.querySelectorAll('.rolled').forEach((node) =>
          play(
            node,
            [
              { transform: 'scale(3)', opacity: 0 },
              { transform: 'scale(.9)', opacity: 1, offset: 0.5 },
              { transform: 'none', opacity: 1 },
            ],
            700,
            1150,
          ),
        )
        break
      }
      case 'production':
      case 'gain': {
        const i = payouts.indexOf(e)
        const start = split + Math.min(i, 4) * 70
        const same = payouts.filter((o) => o.kind === e.kind && (o.kind === 'gain' || (e.kind === 'production' && o.tile === e.tile)))
        const lane = same.indexOf(e) - (same.length - 1) / 2
        const target = pile(e.player, e.resource)
        const from = e.kind === 'gain' ? seat(null) : position(`[data-tile="${e.tile}"]`)
        fly(from, target, centre(target), card(e.resource, e.count, e.player), start, start + (e.kind === 'gain' ? 800 : 1130), lane, e.count)
        if (e.kind === 'production')
          play(
            query(`[data-tile="${e.tile}"] .number-token`),
            [{ transform: 'none' }, { transform: 'scale(1.45)', offset: 0.4 }, { transform: 'none' }],
            split,
            split + 520,
          )
        break
      }
      case 'trade': {
        const board = make('trade-stage')
        const side = (p: number | null) => {
          const name = make('trader')
          const dot = make('dot')
          dot.style.background = p === null ? '#fffaf0' : colors[s.colors[p]]
          name.append(dot, make('words', p === null ? 'Bank' : label(s, p)))
          return name
        }
        const give = card(e.give[0], e.give[1], e.player)
        const take = card(e.take[0], e.take[1], e.partner)
        board.append(side(e.player), side(e.partner), give, take)
        show(board, middle, 0, length, () => {
          play(
            board,
            [
              { transform: 'translate(-50%,-50%) scale(.8)', opacity: 0 },
              { transform: 'translate(-50%,-50%)', opacity: 1, offset: 0.1 },
              { transform: 'translate(-50%,-50%)', opacity: 1, offset: 0.9 },
              { transform: 'translate(-50%,-50%) scale(.9)', opacity: 0 },
            ],
            0,
            length,
          )
          const across = (node: Element, way: number) =>
            play(
              node,
              [
                { transform: 'none' },
                { transform: `translate(${way * 73}px,${way * -46}px) scale(1.04)`, offset: 0.5 },
                { transform: `translate(${way * 146}px,0)` },
              ],
              550,
              1080,
              'ease-in-out',
            )
          across(give, 1)
          across(take, -1)
        })
        break
      }
      case 'steal':
        fly(seat(e.source), seatNode(e.player), seat(e.player), card(null, e.count, e.player), split, split + EXTRA - 120)
        break
      case 'buy':
        fly(seat(null), seatNode(e.player), seat(e.player), card(null, 1, e.player), 0, SINGLE.buy - 120)
        break
      case 'discard':
        fly(seat(e.player), null, seat(null), card(null, 1, e.player), 0, SINGLE.discard)
        break
      case 'play': {
        const node = make('dev-stage', CARDS[e.card])
        node.style.borderColor = colour
        show(node, middle, 0, SINGLE.play, () =>
          play(
            node,
            [
              { transform: 'translate(-50%,-50%) perspective(700px) rotateY(100deg) scale(.7)', opacity: 0 },
              { transform: 'translate(-50%,-50%) perspective(700px) rotateY(0deg) scale(1.06)', opacity: 1, offset: 0.28 },
              { transform: 'translate(-50%,-50%) perspective(700px) rotateY(0deg) scale(1)', opacity: 1, offset: 0.82 },
              { transform: 'translate(-50%,-70%) perspective(700px) rotateY(0deg) scale(.9)', opacity: 0 },
            ],
            0,
            SINGLE.play,
          ),
        )
        break
      }
      case 'reveal': {
        const tile = `[data-tile="${e.tile}"]`
        const at = position(tile)
        const [from, to] = [SINGLE.build - 260, SINGLE.build + 340]
        const cloud = make('found')
        const box = query(tile + ' .land')?.getBoundingClientRect()
        cloud.innerHTML = '<svg viewBox="-55 -64 110 128"><use href="#cloud"/></svg>'
        if (box) cloud.style.width = box.width + 'px'
        show(cloud, at, 0, to, () =>
          play(
            cloud,
            [
              { transform: 'translate(-50%,-50%)', opacity: 1 },
              { transform: 'translate(-50%,-50%)', opacity: 1, offset: from / to },
              { transform: 'translate(-50%,-50%) scale(1.7)', opacity: 0 },
            ],
            0,
            to,
          ),
        )
        for (const part of [' .land', ' .number-token', ' .terrain-key'])
          play(
            query(tile + part),
            [
              { transform: 'scale(.4)', opacity: 0 },
              { transform: 'scale(1.08)', opacity: 1, offset: 0.7 },
              { transform: 'none', opacity: 1 },
            ],
            from,
            to,
          )
        ring(at, '#eaf4f6', 0, from, to)
        break
      }
      case 'robber': {
        const [x, y, size] = pawn(s, e.origin)
        const [u, v, small] = pawn(s, e.tile)
        const at = (a: number, b: number, c: number) => `translate(${a}px, ${b}px) scale(${c})`
        play(
          query('.robber'),
          [
            { transform: at(x, y, size) },
            { transform: at(x, y - 34, 1.7), offset: 0.22 },
            { transform: at(u, v - 44, 1.7), offset: 0.68 },
            { transform: at(u, v, small) },
          ],
          0,
          760,
          'ease-in-out',
        )
        ring(position(`[data-tile="${e.tile}"]`), '#ff8d74', 0, 740, SINGLE.robber)
        break
      }
      case 'build': {
        const road = e.piece === 'road'
        const node = query(`[data-${road ? 'road' : 'site'}="${e.site}"]`)
        ring(centre(node), colors[s.colors[e.player]], 0, 700, SINGLE.build)
        const high = road ? 'scale(2.8)' : 'translateY(-58px) scale(2.8)'
        play(
          node,
          [
            { transform: high, opacity: 0 },
            { transform: high, opacity: 1, offset: 0.24 },
            { transform: high, opacity: 1, offset: 0.52, easing: 'ease-in' },
            { transform: road ? 'scale(.92)' : 'scale(1.18,.8)', opacity: 1, offset: 0.78 },
            { transform: 'none', opacity: 1 },
          ],
          0,
          900,
          'ease-out',
        )
      }
    }
  })
  insert.forEach((start) => start())
  return animations
}
