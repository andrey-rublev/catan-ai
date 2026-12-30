import type { BoardData } from './types'

export const kinds = ['wood', 'brick', 'sheep', 'wheat', 'ore']
export const cardNames = [
  'Knight',
  'Road building',
  'Year of plenty',
  'Monopoly',
  'Victory point',
]
/** The piece colours that sets come in, readable on the island. */
export const paints: Record<string, string> = {
  red: '#d93b30',
  blue: '#2f78d0',
  white: '#f4f1e6',
  orange: '#f08a24',
  green: '#2f9556',
  brown: '#8a5a35',
  yellow: '#f2ce3b',
  black: '#3a3d44',
  purple: '#8a45bd',
}

export type Happening = {
  kind: string
  seat?: number | null
  site?: number | null
  tile?: number | null
  victim?: number | null
  partner?: number | null
  total?: number | null
  give?: number[] | null
  take?: number[] | null
  cards?: number[] | null
  amounts?: number[] | null
  resource?: number | null
  card?: number | null
}
export type Island = {
  resources: number[]
  numbers: number[]
  harbors: number[]
  harbor_edges: number[]
}
export type Position = {
  owners: number[]
  buildings: number[]
  roads: number[]
  robber: number
  counts: number[]
  hand: number[]
  dev_counts: number[]
  dev_cards: number[]
  knights: number[]
  largest_army: number | null
  longest_road: number | null
  turn_player: number
  rolled: boolean
}
export type Start = {
  island: Island
  players: string[]
  colors: string[]
  me: number
  position: Position | null
}
export type Known = {
  sure: number[]
  most: number[]
  mean: number[]
  some: number[]
}
export type Entry = {
  index: number
  text: string
  source: 'manual' | 'camera' | 'voice'
  also: string[]
  implied: boolean
  forced: boolean
  kind: string
  seat: number | null
  heard: string | null
}
export type Question = {
  id: number
  text: string
  what: string
  field: string
  options: number[]
  kind: string
  seat: number | null
  source: string
  heard: string | null
  replaces: number | null
}
export type Look = {
  found: boolean
  still: boolean
  fit: number
  outline: [number, number][] | null
  dice: [number, number][]
  covered: number
  other: boolean
  compared: boolean
  waiting: boolean
  differences: { text: string; index: number | null; event: Happening | null }[]
}
export type Shot = {
  id: string
  rev: number
  board: BoardData
  players: string[]
  colors: string[]
  me: number
  phase: string
  turn: number
  current_player: number
  turn_player: number
  dice_roll: number
  robber: number
  owners: number[]
  buildings: number[]
  roads: number[]
  free_roads: number
  pending: number[]
  winner: number | null
  points: number[]
  knights: number[]
  longest_road: number | null
  largest_army: number | null
  road_lengths: number[]
  trade_rates: number[][]
  dev_counts: number[]
  dev_cards: number[]
  deck_size: number
  card_counts: number[]
  hand: number[]
  bank: number[]
  hands: Known[]
  uncounted: number[]
  sites: {
    road: number[]
    settlement: number[]
    city: number[]
    robber: number[]
  }
  offer: {
    seat: number
    give: number[]
    take: number[]
    to: number | null
    text: string
  } | null
  log: Entry[]
  entries: number
  can_redo: boolean
  notes: { source: string; text: string; result: string; time: number }[]
  questions: Question[]
  auto: boolean
  agreed: boolean
  live: { camera: boolean; voice: boolean }
  keep_media: boolean
  look: Look | null
}
export type Suggestion = {
  id: number
  kind: string
  a: number
  b: number
  label: string
  chance: number | null
  reason: string
  event: Happening | null
}
export type Advice = {
  rev: number
  source: string
  chances: number[] | null
  moves: Suggestion[]
  note: string | null
}
export type Ready = { camera: boolean; speech: string | null; expert: boolean }
export type PhotoIsland = Island & {
  robber: number
  doubt_tiles: number[]
  doubt_edges: number[]
  colors: [string, number][]
  pieces: {
    buildings: number[]
    owners: number[]
    roads: number[]
    colors: string[]
  } | null
}
export type Key = { id: string; token: string }
export type Saved = Key & { names: string[]; time: number }

/** The rules need more, or have doubts, before they accept an entry. */
export class Refusal extends Error {
  constructor(
    public status: 'needs' | 'doubt' | 'impossible',
    reason: string,
    public field: string,
    public options: number[],
  ) {
    super(reason)
  }
}

export async function call<T>(
  path: string,
  key?: Key,
  body?: unknown,
): Promise<T> {
  const raw = body instanceof Blob
  const response = await fetch('/api/table' + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: {
      ...(key && { 'X-Table': key.token }),
      ...(body !== undefined && !raw && { 'Content-Type': 'application/json' }),
    },
    body: raw ? body : body === undefined ? undefined : JSON.stringify(body),
    cache: 'no-store',
  }).catch(() => {
    throw new Error(
      'Catan AI does not answer. Is it still running on the computer?',
    )
  })
  const data = await response.json().catch(() => ({}))
  if (data.refused) {
    const { status, reason, field, options } = data.refused
    throw new Refusal(status, reason, field, options)
  }
  if (response.ok) return data as T
  const detail = data.detail
  const text = Array.isArray(detail)
    ? detail[0].msg.replace(/^Value error, /, '')
    : detail
  throw new Error(text || 'Something went wrong. Please try again.')
}

const shelf = 'tidehold-tables'
export const savedTables = (): Saved[] => {
  try {
    return JSON.parse(localStorage.getItem(shelf) ?? '[]')
  } catch {
    return []
  }
}
export function remember(table: Saved) {
  const rest = savedTables().filter((t) => t.id !== table.id)
  localStorage.setItem(shelf, JSON.stringify([table, ...rest].slice(0, 6)))
}
export function forget(id: string) {
  localStorage.setItem(
    shelf,
    JSON.stringify(savedTables().filter((t) => t.id !== id)),
  )
}

export function openLive(key: Key, role: 'screen' | 'camera' | 'voice') {
  const socket = new WebSocket(
    `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/table/${key.id}/live`,
  )
  socket.binaryType = 'arraybuffer'
  // The token goes in the first message, never in the address.
  socket.addEventListener('open', () =>
    socket.send(JSON.stringify({ role, token: key.token })),
  )
  return socket
}

const denied = (error: unknown, what: string) =>
  error instanceof DOMException && error.name === 'NotAllowedError'
    ? `This browser did not allow the ${what}.`
    : `The ${what} did not start.`

export type Sensor = {
  stop: () => void
  stream: MediaStream
  send: (note: object) => void
}

/** Show the camera in ``video``. */
export async function openCamera(video: HTMLVideoElement) {
  const stream = await navigator.mediaDevices
    .getUserMedia({
      video: {
        facingMode: 'environment',
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
    })
    .catch((e) => {
      throw new Error(denied(e, 'camera'))
    })
  video.srcObject = stream
  try {
    await video.play()
  } catch {
    closeCamera(stream, video)
    throw new Error('The camera did not start.')
  }
  return stream
}
export function closeCamera(stream: MediaStream, video: HTMLVideoElement) {
  stream.getTracks().forEach((t) => t.stop())
  if (video.srcObject === stream) video.srcObject = null
}
export function grab(video: HTMLVideoElement, canvas: HTMLCanvasElement) {
  const scale = Math.min(
    1,
    1600 / Math.max(video.videoWidth, video.videoHeight),
  )
  canvas.width = video.videoWidth * scale
  canvas.height = video.videoHeight * scale
  canvas.getContext('2d')!.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise<Blob | null>((done) =>
    canvas.toBlob(done, 'image/jpeg', 0.88),
  )
}

/** Send a camera frame whenever the computer is ready for one. */
export async function startCamera(
  key: Key,
  video: HTMLVideoElement,
  heard: (look: Look & { error?: string }) => void,
  ended: () => void,
): Promise<Sensor> {
  const stream = await openCamera(video)
  const canvas = document.createElement('canvas')
  const socket = openLive(key, 'camera')
  let timer = 0
  let done = false
  const stop = () => {
    if (done) return
    done = true
    clearTimeout(timer)
    closeCamera(stream, video)
    socket.close()
    ended()
  }
  const send = () => {
    if (done || !video.videoWidth)
      return void (timer = window.setTimeout(send, 300))
    void grab(video, canvas).then(
      (blob) => blob && !done && socket.readyState === 1 && socket.send(blob),
    )
  }
  socket.addEventListener('open', send)
  socket.addEventListener('message', (e) => {
    if (done) return
    heard(JSON.parse(e.data))
    timer = window.setTimeout(send, 450)
  })
  socket.addEventListener('close', stop)
  stream.getTracks().forEach((t) => t.addEventListener('ended', stop))
  return { stop, stream, send: () => {} }
}

/** Send microphone sound as 16-bit samples at 16 kHz. */
export async function startMicrophone(
  key: Key,
  heard: (note: { ready?: string; text?: string; error?: string }) => void,
  ended: () => void,
): Promise<Sensor> {
  // The browser's own clean-up distorts speech for the recogniser, which levels and cleans the sound itself.
  const stream = await navigator.mediaDevices
    .getUserMedia({
      audio: {
        channelCount: 1,
        noiseSuppression: false,
        echoCancellation: false,
        autoGainControl: false,
      },
    })
    .catch((e) => {
      throw new Error(denied(e, 'microphone'))
    })
  const audio = new AudioContext()
  try {
    await audio.audioWorklet.addModule('/mic.js')
  } catch {
    stream.getTracks().forEach((t) => t.stop())
    void audio.close()
    throw new Error('The microphone did not start.')
  }
  const node = new AudioWorkletNode(audio, 'mic', { numberOfOutputs: 0 })
  audio.createMediaStreamSource(stream).connect(node)
  const socket = openLive(key, 'voice')
  let done = false
  let ready = false
  const stop = () => {
    if (done) return
    done = true
    stream.getTracks().forEach((t) => t.stop())
    void audio.close()
    socket.close()
    ended()
  }
  const step = audio.sampleRate / 16000
  node.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
    // The app's own voice is not table talk.
    if (done || !ready || socket.readyState !== 1 || speechSynthesis.speaking)
      return
    const out = new Int16Array(Math.floor(data.length / step))
    for (let i = 0; i < out.length; i++) {
      // Average the samples that fall together, which also keeps high tones from folding back.
      const from = Math.floor(i * step)
      const to = Math.max(from + 1, Math.floor((i + 1) * step))
      let sum = 0
      for (let j = from; j < to; j++) sum += data[j]
      out[i] = Math.max(-1, Math.min(1, sum / (to - from))) * 32767
    }
    socket.send(out.buffer)
  }
  socket.addEventListener('message', (e) => {
    if (done) return
    const note = JSON.parse(e.data)
    ready ||= Boolean(note.ready)
    heard(note)
  })
  socket.addEventListener('close', stop)
  stream.getTracks().forEach((t) => t.addEventListener('ended', stop))
  return {
    stop,
    stream,
    send: (note) =>
      socket.readyState === 1 && socket.send(JSON.stringify(note)),
  }
}

/** Read a line aloud with a voice that is installed on this device. */
export function speak(text: string) {
  const voice = speechSynthesis
    .getVoices()
    .find((v) => v.localService && v.lang.startsWith('en'))
  if (!voice) return
  const line = new SpeechSynthesisUtterance(text)
  line.voice = voice
  speechSynthesis.cancel()
  speechSynthesis.speak(line)
}
