import { label, resources, type Frame, type XY } from './types'

const cards = ([resource, n]: XY) => n + ' ' + resources[resource].toLowerCase()

// Use public effects, including actual payouts after shortages. Never inspect a hand.
export function describeMove(before: Frame, after: Frame) {
  if (after.took_back) return 'You took back your last move.'
  const name = (p: number) => label(before, p)
  const actor = name(before.current_player)
  const events = after.events ?? []
  const lines: string[] = []
  if (!events.length || ['steal', 'play', 'buy', 'discard'].includes(events[0].kind)) {
    const entry = after.log.at(-1)
    if (entry) lines.push(actor + ' ' + entry[1] + '.')
  }
  for (const event of events) {
    switch (event.kind) {
      case 'dice':
        lines.push(actor + ' rolled ' + event.total + '.')
        if (events.length === 1 && event.total !== 7) lines.push('No production.')
        break
      case 'production':
      case 'gain':
        lines.push(name(event.player) + ' gained ' + cards([event.resource, event.count]) + '.')
        break
      case 'build':
        lines.push(
          name(event.player) +
            ' built a ' +
            event.piece +
            ' at ' +
            (event.piece === 'road' ? 'edge ' : 'site ') +
            (event.site + 1) +
            '.',
        )
        break
      case 'reveal':
        lines.push(
          'New land: ' +
            (resources[event.resource] ?? 'desert').toLowerCase() +
            (event.number ? ' ' + event.number : '') +
            '.',
        )
        break
      case 'robber': {
        const { numbers, resources: land } = after.board
        lines.push(
          actor +
            ' moved the robber to tile ' +
            (event.tile + 1) +
            ', ' +
            (resources[land[event.tile]] ?? 'desert') +
            (numbers[event.tile] ? ' ' + numbers[event.tile] : '') +
            '.',
        )
        break
      }
      case 'steal':
        lines.push(
          name(event.player) +
            ' stole ' +
            event.count +
            (event.count === 1 ? ' card' : ' cards') +
            ' from ' +
            (event.source === before.player ? 'you' : name(event.source)) +
            '.',
        )
        break
      case 'trade':
        lines.push(
          name(event.player) +
            ' traded ' +
            cards(event.give) +
            ' for ' +
            cards(event.take) +
            ' with ' +
            (event.partner === null
              ? 'the bank'
              : event.partner === before.player
                ? 'you'
                : name(event.partner)) +
            '.',
        )
    }
  }
  for (const key of ['longest_road', 'largest_army'] as const) {
    const holder = after[key]
    if (holder === before[key]) continue
    const award = key === 'longest_road' ? 'Longest Road' : 'Largest Army'
    lines.push(
      holder === null ? award + ' is unclaimed.' : name(holder) + ' claimed ' + award + '.',
    )
  }
  if (after.scores)
    lines.push(
      after.winner === null
        ? 'Game drawn.'
        : name(after.winner) + ' won with ' + after.scores[after.winner] + ' victory points.',
    )
  else if (after.player === after.current_player && before.current_player !== after.player)
    lines.push('Your turn.')
  return lines.join(' ')
}

// Consume revisions at playback time, including frames coalesced into one React render.
export function narration() {
  let pending: string[] = []
  const ready: string[] = []
  function flush() {
    if (pending.length) ready.push(pending.join(' '))
    pending = []
  }
  return {
    reset() {
      pending = []
      ready.length = 0
    },
    add(before: Frame, after: Frame) {
      pending.push(describeMove(before, after))
      if (
        after.paused ||
        after.scores ||
        after.turn !== before.turn ||
        after.setup_index !== before.setup_index ||
        before.seats[before.current_player] === 'human' ||
        after.seats[after.current_player] === 'human'
      )
        flush()
    },
    publish(paused: boolean) {
      if (paused) flush()
      // Native modal dialogs make the rest of the tree inert.
      const region =
        document.querySelector('dialog[open] .announcer') ?? document.querySelector('.announcer')
      if (!region) return
      for (const text of ready.splice(0)) {
        const line = document.createElement('p')
        line.textContent = text
        region.append(line)
        if (region.childElementCount > 4) region.firstElementChild?.remove()
      }
    },
  }
}
