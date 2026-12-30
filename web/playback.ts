import { narration } from './announce'
import { useLayoutEffect, useRef, useState } from 'react'
import { sound } from './audio'
import { animateTurn, moveLength } from './turnMotion'
import type { Frame } from './types'

type Display = { frame: Frame; duration: number; previous?: Frame }

const cue = {
  dice: 'dice',
  production: 'dice',
  build: 'build',
  reveal: 'build',
  robber: 'robber',
  steal: 'robber',
  trade: 'trade',
  play: 'trade',
  buy: 'card',
  gain: 'card',
  discard: 'card',
} as const

/** Whether nobody at this screen makes the next move: an AI does, or the server declines for you. */
const automatic = (s: Frame) => s.seats[s.current_player] !== 'human' || !!s.forced

// The socket keeps receiving moves during playback. Delay only presentation,
// never the server clock, local commands, reconnects, or seat changes.
export function usePlayback(motion: string, token: string) {
  const [display, show] = useState<Display>()
  const queue = useRef<Frame[]>([])
  const latest = useRef<Frame | undefined>(undefined)
  const [speech] = useState(narration)
  const timer = useRef(0)
  // When the move on screen has been shown in full.
  const free = useRef(0)
  const [settled, settle] = useState(-1)
  const speed = useRef(motion)
  const effects = useRef<Animation[]>([])

  function clear() {
    clearTimeout(timer.current)
    timer.current = 0
    queue.current = []
    effects.current.forEach((a) => a.cancel())
    effects.current = []
  }
  function reset() {
    clear()
    speech.reset()
    latest.current = undefined
    free.current = 0
  }
  function drain() {
    timer.current = 0
    const frame = queue.current.shift()
    if (!frame) return
    const previous = latest.current
    if (previous) speech.add(previous, frame)
    latest.current = frame
    const full = speed.current === 'full'
    let duration = 0
    if (previous && speed.current !== 'off' && !document.hidden) {
      duration = moveLength(previous, frame) * (full ? 1 : 0.4)
      if (automatic(previous)) {
        // The chosen AI speed also sets how long its moves are shown.
        if (!frame.paused) duration *= Math.max(0.04, Math.min(1.4, 0.4 + (0.6 * frame.delay_ms) / 550))
        if (frame.delay_ms < 100 && !frame.paused) duration *= 0.1
        // A table without people never waits for the screen, so catch up when it runs ahead.
        const behind = queue.current.length + 1
        duration *= Math.min(1, (frame.player === null ? 3 : 12) / behind)
        duration = duration < 30 ? 0 : Math.round(duration)
        if (duration && !frame.scores) timer.current = window.setTimeout(drain, duration)
      }
    }
    free.current = performance.now() + duration
    show({ frame, previous, duration })
    if (!timer.current && queue.current.length) timer.current = window.setTimeout(drain, 0)
  }
  function receive(frame: Frame) {
    const tail = queue.current.at(-1) ?? latest.current
    if (!tail || frame.rev < tail.rev || frame.rev > tail.rev + 1 || frame.player !== tail.player) {
      reset()
    } else if (frame.rev === tail.rev) {
      // Pause, speed and invitation broadcasts carry the same revision.
      if (
        queue.current.length &&
        (tail.paused !== frame.paused || tail.delay_ms !== frame.delay_ms)
      ) {
        // An explicit playback control takes precedence over queued visuals.
        queue.current[queue.current.length - 1] = frame
        catchUp()
      } else if (queue.current.length) queue.current[queue.current.length - 1] = frame
      else {
        latest.current = frame
        show((current) => current && { ...current, frame })
      }
      return
    }
    queue.current.push(frame)
    if (timer.current) return
    // Your own moves never wait, but an AI's move lets yours finish first.
    const wait = latest.current && automatic(latest.current) ? free.current - performance.now() : 0
    if (wait > 0) timer.current = window.setTimeout(drain, wait)
    else drain()
  }

  function catchUp() {
    for (const frame of queue.current) {
      if (latest.current) speech.add(latest.current, frame)
      latest.current = frame
    }
    if (queue.current.length) show({ frame: latest.current!, duration: 0 })
    clear()
    free.current = 0
    settle(latest.current?.rev ?? -1)
  }
  useLayoutEffect(() => {
    speed.current = motion
    catchUp()
    document.addEventListener('visibilitychange', catchUp)
    return () => document.removeEventListener('visibilitychange', catchUp)
  }, [motion])
  useLayoutEffect(() => reset, [token])
  useLayoutEffect(() => {
    if (display) speech.publish(display.frame.paused)
  }, [display])

  useLayoutEffect(() => {
    if (!display) return
    const { frame, previous, duration } = display
    if (!previous) {
      if (!frame.rev && frame.current_player === frame.player) sound('turn')
      return
    }
    const event = frame.events?.[0]
    if (frame.scores && frame.winner !== null)
      sound(frame.player === null || frame.winner === frame.player ? 'win' : 'lose')
    else if (event)
      sound(cue[event.kind])
    if (
      !frame.scores &&
      frame.current_player === frame.player &&
      previous.current_player !== frame.player
    )
      sound('turn')
    effects.current = effects.current.filter((a) => a.playState === 'running')
    if (!duration) return
    effects.current.push(...animateTurn(previous, frame, duration))
    const timers = [window.setTimeout(() => settle(frame.rev), duration)]
    if (frame.events && frame.events.length > 1 && frame.events[1].kind === 'production')
      timers.push(window.setTimeout(() => sound('card'), duration * 0.85))
    return () => timers.forEach(clearTimeout)
  }, [display?.frame.rev])
  // True while the latest move is still being shown. Questions about it wait until then.
  const busy = !!display?.duration && settled !== display.frame.rev
  return { state: display?.frame, busy, receive, reset }
}
