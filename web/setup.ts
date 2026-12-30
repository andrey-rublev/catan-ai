import type { Setup } from './types'

/** The lobby choices of the last game started in this browser. */
export type Lineup = {
  count: number
  watch: boolean
  roles: string[]
  palette: number[]
  touch: boolean
  trades: boolean
  model: string
  /** The kind of island. Empty for the standard one. */
  map: string
}

const KEY = 'tidehold:lineup'
export const initial = ['you', 'heuristic', 'heuristic', 'heuristic']
const fresh: Lineup = {
  count: 4,
  watch: false,
  roles: initial,
  palette: [0, 1, 2, 3],
  touch: false,
  trades: true,
  model: '',
  map: '',
}

/** A finished game's island, to start another game on. */
export type Island = { seed: number; touch: boolean; map?: string | null }

/** Imported games can hold any whole number, but the lobby's seed field takes up to 12 digits. */
export const reusable = (seed: number) => seed >= 0 && seed < 1e12

export const randomSeed = () => Math.floor(Math.random() * 900000) + 100000

/** Saved data can come from an older version, so anything unusable means a fresh lobby. */
export function loadLineup(known: string[]): Lineup {
  try {
    const x = { ...fresh, ...JSON.parse(localStorage.getItem(KEY) || '{}') } as Lineup
    const people = x.roles.slice(0, x.count).filter((r) => r === 'you').length
    const usable =
      [2, 3, 4].includes(x.count) &&
      x.roles.length === 4 &&
      x.roles.every((r) => known.includes(r)) &&
      people === (x.watch ? 0 : 1) &&
      (!x.watch || !x.roles.some((r) => r === 'local' || r === 'remote')) &&
      [...x.palette].sort().join() === '0,1,2,3' &&
      typeof x.model === 'string' &&
      typeof x.map === 'string'
    return usable ? x : fresh
  } catch {
    return fresh
  }
}

export function saveLineup(lineup: Lineup) {
  localStorage.setItem(KEY, JSON.stringify(lineup))
}

/** The same table again, on its own island or on a new one. */
export const rematch = (setup: Setup, sameIsland: boolean, delay: number): Setup => ({
  ...setup,
  delay_ms: delay,
  seed: sameIsland ? setup.seed : randomSeed(),
})
