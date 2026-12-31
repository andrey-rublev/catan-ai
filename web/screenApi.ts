import type { BoardData, Move } from './types'

export type Sight = {
  key: string
  /** What the picture shows. It is the same twice in a row once nothing moves any more. */
  look: string
  board: BoardData
  players: string[]
  colors: string[]
  me: number
  turn: number
  owners: number[]
  buildings: number[]
  roads: number[]
  robber: number
  points: number[]
  cards: number[]
  hand: number[]
  dev_cards: number
  /** Which ones, as far as that is known. A played one is taken away. */
  held: number[]
  dice: [number, number] | null
  notes: string[]
  /** null: the coach started watching in the middle of the turn. */
  rolled: boolean | null
  /** Changes when something happened that ends what the viewer said by hand. */
  moment: string
  phase: string
  discard: number
  offer: { seat: number; get: number[]; give: number[] } | null
}
export type Pick = Move & {
  chance: number | null
  reason: string
  event?: { give?: number[]; take?: number[] } | null
}
export type Advice = {
  key: string
  source: string
  chances: number[] | null
  moves: Pick[]
  note: string | null
  /** The moves are for the viewer's next turn. Somebody else is playing. */
  ahead: boolean
}
export type Now = 'auto' | 'main' | 'roll' | 'robber' | 'discard'

async function answer<T>(request: Promise<Response>): Promise<T> {
  const response = await request.catch(() => {
    throw new Error('Catan AI does not answer. Is it still open?')
  })
  const data = await response.json().catch(() => ({}))
  if (response.ok) return data as T
  throw new Error(typeof data.detail === 'string' ? data.detail : 'That did not work.')
}

/** The widest picture that is sent. Larger ones are shrunk first. */
const widest = 2560

/** Whether two pictures are the same, pixel by pixel. */
export function same(a: ImageData | undefined, b: ImageData) {
  if (!a || a.width !== b.width || a.height !== b.height) return false
  const x = new Uint32Array(a.data.buffer)
  const y = new Uint32Array(b.data.buffer)
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false
  return true
}

/** Plain pixels of the shared window. They go to Catan AI on this computer only. */
export function snap(video: HTMLVideoElement, canvas: HTMLCanvasElement): ImageData | null {
  if (!video.videoWidth || !video.videoHeight) return null
  const scale = Math.min(1, widest / video.videoWidth)
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  if (Math.min(canvas.width, canvas.height) < 200) return null
  const pen = canvas.getContext('2d', { willReadFrequently: true })!
  pen.drawImage(video, 0, 0, canvas.width, canvas.height)
  return pen.getImageData(0, 0, canvas.width, canvas.height)
}

export type Swap = { get: number[]; give: number[] }

export function look(picture: ImageData, watch: string, now: Now, dev: number[], swap: Swap) {
  const query = new URLSearchParams({
    width: String(picture.width),
    height: String(picture.height),
    now,
    watch,
    agreed: 'true',
  })
  if (dev.some(Boolean)) query.set('dev', dev.join(','))
  if (swap.get.some(Boolean) && swap.give.some(Boolean))
    query.set('offer', [...swap.get, ...swap.give].join(','))
  return answer<Sight | { unclear: string }>(
    fetch('/api/screen?' + query, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: new Blob([picture.data as Uint8ClampedArray<ArrayBuffer>]),
      cache: 'no-store',
    }),
  )
}

/** Tell the coach that nobody took this offer, so that it suggests something else. */
export const refused = (watch: string, give: number[], take: number[]) =>
  answer<object>(
    fetch(
      '/api/screen/refused?' + new URLSearchParams({ watch, offer: [...give, ...take].join() }),
      {
        method: 'POST',
      },
    ),
  )

export const advise = (key: string) =>
  answer<Advice>(fetch(`/api/screen/${key}/advice`, { cache: 'no-store' }))

export type Over = { running: boolean; error: string | null }
/** The coach above the game, on this computer's own screen. */
export const over = (method: 'GET' | 'POST' | 'DELETE') =>
  answer<Over>(
    fetch('/api/screen/over' + (method === 'POST' ? '?agreed=true' : ''), {
      method,
      cache: 'no-store',
    }),
  )

/** A clock that keeps ticking while the page lies behind the game. Browsers slow normal timers down there. */
export function ticker(every: number, tick: () => void) {
  const code = `setInterval(() => postMessage(0), ${every})`
  const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))
  const worker = new Worker(url)
  worker.onmessage = tick
  return () => {
    worker.terminate()
    URL.revokeObjectURL(url)
  }
}
