export type XY = [number, number]
export type BoardData = {
  tile_xy: XY[]
  vertex_xy: XY[]
  edge_vertices: XY[]
  harbor_edges: number[]
  harbors: number[]
  resources: number[]
  numbers: number[]
  vertex_tiles: number[][]
  /** Tiles that nobody has seen yet. Only islands with a name have any. */
  fog?: number[]
  name?: string
}
export type Move = { id: number; kind: string; a: number; b: number; label: string }
/** What the server needs to open a table. */
export type Setup = {
  seats: string[]
  remote: number[]
  colors: number[]
  delay_ms: number
  seed: number
  separate_red: boolean
  island?: string | null
  player_trades: boolean
  checkpoint: string | null
}
export type Session = {
  setup?: Setup
  guest?: boolean
  id: string
  tokens: Record<string, number | null>
  invites: Record<string, number>
}
export type TurnEvent =
  | { kind: 'dice'; total: number }
  | { kind: 'production'; tile: number; player: number; resource: number; count: number }
  | { kind: 'build'; piece: 'road' | 'settlement' | 'city'; site: number; player: number }
  | { kind: 'reveal'; tile: number; resource: number; number: number }
  | { kind: 'robber'; origin: number; tile: number }
  | { kind: 'steal'; source: number; player: number; count: number }
  | { kind: 'trade'; player: number; partner: number | null; give: XY; take: XY }
  | { kind: 'buy'; player: number }
  | { kind: 'discard'; player: number }
  | { kind: 'play'; card: number; player: number }
  | { kind: 'gain'; player: number; resource: number; count: number }
export type Frame = {
  events?: TurnEvent[]
  board: BoardData
  rev: number
  phase: string
  turn: number
  player: number | null
  current_player: number
  turn_player: number
  offer: Move | null
  accepted: number[]
  offers_left: number
  trade_result: 'DECLINE' | 'CANCEL' | 'CONFIRM' | null
  seats: string[]
  search: boolean[]
  backends?: ('torch' | 'portable' | null)[]
  setup_index: number
  requested: string[]
  colors: number[]
  actions: Move[]
  winner: number | null
  owners: number[]
  buildings: number[]
  roads: number[]
  robber: number
  scores?: number[]
  visible_vp: number[]
  my_vp: number
  knights: number[]
  road_lengths: number[]
  largest_army: number | null
  longest_road: number | null
  pending_discards: number[]
  free_roads: number
  resources: number[]
  resource_counts: number[]
  dev_cards: number[]
  dev_counts: number[]
  deck_size: number
  bank: number[]
  trade_rates: number[][]
  log: [number, string][]
  /** Set only at a table with one person. */
  can_take_back?: boolean
  took_back?: boolean
  /** The current player can't pay for the pending offer. The server declines it for them. */
  forced?: boolean
  paused: boolean
  delay_ms: number
  roll: { rev: number; total: number; gains: number[] } | null
}
export const names = ['Coral', 'Blue', 'Gold', 'Violet']
export const colors = ['#ea5946', '#3386d9', '#eea923', '#9665cf'].map(
  (hex, i) => 'var(--player' + i + ', ' + hex + ')',
)
export const resources = ['Wood', 'Brick', 'Sheep', 'Wheat', 'Ore']
export const levels: Record<string, string> = {
  heuristic: 'Medium · Strategy bot',
  random: 'Easy · Random',
  neural: 'Hard · Trained AI with search',
  expert: 'Expert · Sharper trader',
  human: 'Human',
  road: 'Scout · Longest road',
  army: 'Marshal · Knights',
  city: 'Architect · Cities',
  raider: 'Raider · Robber',
  port: 'Merchant · Harbors',
}
/** Table mode follows real people, so it brings their names. */
export type PublicSeat = Pick<Frame, 'player' | 'seats' | 'colors'> & { people?: string[] }
export const label = (s: PublicSeat, i: number) =>
  s.people?.[i] ??
  (i === s.player ? 'You' : (s.seats[i] === 'human' ? '' : 'AI ') + names[s.colors[i]])
/** A line of the game log with names in place of seat numbers. */
export const logText = (s: PublicSeat, text: string) =>
  text.replace(/seat (\d+)/g, (_, seat) =>
    Number(seat) - 1 === s.player ? 'you' : label(s, Number(seat) - 1),
  )
/** Two dice that make this total. The engine only draws the total. */
export function diceValues({ rev, total }: { rev: number; total: number }): XY {
  const low = Math.max(total - 6, 1)
  const first = low + (rev % (Math.min(6, total - 1) - low + 1))
  return [first, total - first]
}
/** Where the pips of each face sit in a grid of three by three. */
export const dicePips = [
  [4],
  [0, 8],
  [0, 4, 8],
  [0, 2, 6, 8],
  [0, 2, 4, 6, 8],
  [0, 2, 3, 5, 6, 8],
]
export async function post(path: string, body: unknown): Promise<Session> {
  const r = await fetch('/api/' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok)
    throw new Error(
      path === 'join'
        ? 'This invitation is invalid or has already been used.'
        : 'Could not create the game. Check your settings.',
    )
  return r.json()
}
