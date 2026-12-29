import { useEffect } from 'react'

// Each note is frequency, onset, decay (seconds), and optional ending frequency.
const cues = {
  dice: [
    [420, 0, 0.045, 135],
    [780, 0.041, 0.05, 190],
    [510, 0.095, 0.04, 125],
    [630, 0.16, 0.055, 170],
  ],
  build: [
    [205, 0, 0.1, 85],
    [390, 0.05, 0.13, 180],
  ],
  card: [
    [660, 0, 0.06, 990],
    [880, 0.07, 0.08, 1320],
  ],
  trade: [
    [587, 0, 0.16],
    [880, 0.065, 0.18],
  ],
  robber: [
    [294, 0, 0.26, 110],
    [147, 0.075, 0.21, 73],
  ],
  turn: [
    [523, 0, 0.23],
    [784, 0.11, 0.27],
  ],
  win: [
    [523, 0, 0.24],
    [659, 0.09, 0.24],
    [784, 0.18, 0.25],
    [1047, 0.28, 0.44],
  ],
  lose: [
    [392, 0, 0.24],
    [330, 0.14, 0.26],
    [262, 0.28, 0.4],
  ],
}
let context: AudioContext | undefined
let master: GainNode | undefined

export function unlockAudio(event: Event, volume: number) {
  if (!event.isTrusted || !window.AudioContext) return
  try {
    if (!context) {
      context = new AudioContext()
      master = context.createGain()
      master.connect(context.destination)
    }
    master!.gain.value = volume / 100
    if (context.state === 'suspended') void context.resume().catch(() => {})
  } catch {
    // The table also works on devices without an available audio output.
  }
}

export function useAudio(enabled: boolean, volume: number) {
  useEffect(() => {
    if (master) master.gain.value = enabled ? volume / 100 : 0
    if (!enabled) return
    const unlock = (event: Event) => unlockAudio(event, volume)
    const gestures = ['pointerup', 'keydown', 'click']
    gestures.forEach((name) => window.addEventListener(name, unlock, true))
    return () => gestures.forEach((name) => window.removeEventListener(name, unlock, true))
  }, [enabled, volume])
}

export function sound(cue: keyof typeof cues) {
  if (!context || !master || context.state !== 'running' || !master.gain.value || document.hidden)
    return
  const now = context.currentTime
  for (const [hz, offset, decay, end] of cues[cue]) {
    const tone = context.createOscillator()
    const gain = context.createGain()
    const start = now + offset
    tone.type = end ? 'triangle' : 'sine'
    tone.frequency.setValueAtTime(hz, start)
    if (end) tone.frequency.exponentialRampToValueAtTime(end, start + decay)
    gain.gain.setValueAtTime(0, start)
    gain.gain.linearRampToValueAtTime(0.12, start + 0.005)
    gain.gain.exponentialRampToValueAtTime(0.0001, start + decay)
    tone.connect(gain).connect(master)
    tone.start(start)
    tone.stop(start + decay)
  }
}
