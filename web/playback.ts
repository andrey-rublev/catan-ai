import { narration } from './announce'
import { useLayoutEffect, useRef, useState } from 'react'
import { sound } from './audio'
import { animateTurn } from './turnMotion'
import type { Frame } from './types'

type Display = { frame: Frame; duration: number; previous?: Frame }

// The socket keeps receiving moves during playback. Delay only presentation,
// never the server clock, local commands, reconnects, or seat changes.
export function usePlayback(motion: string, token: string) {
  const [display, show] = useState<Display>()
  const queue = useRef<Frame[]>([])
  const latest = useRef<Frame | undefined>(undefined)
  const [speech] = useState(narration)
  const timer = useRef(0)
  const budget = useRef({ turn: -1, used: 0 })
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
    budget.current = { turn: -1, used: 0 }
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
    if (previous && frame.events?.length && speed.current !== 'off' && !document.hidden) {
      const bot = previous.seats[previous.current_player] !== 'human'
      const base = frame.events.length > 1 ? 700 : frame.events[0].kind === 'trade' ? 460 : 340
      duration = full ? base : Math.round(base * 0.36)
      if (bot) {
        const turn = previous.turn || -1 - previous.setup_index
        if (budget.current.turn !== turn) budget.current = { turn, used: 0 }
        // Switching to Quick can lower the cap below time already played.
        const remaining = Math.max(0, (full ? 1600 : 540) - budget.current.used)
        // At the spectator slider's fastest setting keep even long games short.
        const pace = frame.paused
          ? base
          : Math.max(full ? 85 : 32, frame.delay_ms * (full ? 1.6 : 1))
        duration = Math.min(remaining, duration, pace)
        budget.current.used += duration
        if (duration && !frame.scores) timer.current = window.setTimeout(drain, duration)
      }
    }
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
    if (!timer.current) drain()
  }

  function catchUp() {
    for (const frame of queue.current) {
      if (latest.current) speech.add(latest.current, frame)
      latest.current = frame
    }
    if (queue.current.length) show({ frame: latest.current!, duration: 0 })
    clear()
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
      sound(event.kind === 'steal' ? 'robber' : event.kind === 'production' ? 'dice' : event.kind)
    if (
      !frame.scores &&
      frame.current_player === frame.player &&
      previous.current_player !== frame.player
    )
      sound('turn')
    effects.current = effects.current.filter((a) => a.playState === 'running')
    if (duration) effects.current.push(...animateTurn(frame, duration))
  }, [display?.frame.rev])
  return { state: display?.frame, receive, reset }
}
