import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Camera,
  CameraOff,
  Hand,
  Mic,
  MicOff,
  Radio,
  Settings,
} from 'lucide-react'
import { Modal } from './Modal'
import {
  call,
  closeCamera,
  grab,
  openCamera,
  startCamera,
  startMicrophone,
  type Entry,
  type Happening,
  type Key,
  type Look,
  type Ready,
  type Sensor,
  type Shot,
} from './tableApi'

type Kind = 'camera' | 'voice'
type Wish = Record<Kind, boolean>
const names = { camera: 'Camera', voice: 'Microphone' }
const both: Kind[] = ['camera', 'voice']
/** Browsers give out a live camera and microphone only on secure pages. */
export const secure = () => window.isSecureContext && !!navigator.mediaDevices
const shelf = 'tidehold-sensors'
const remembered = (): Wish => {
  try {
    return {
      camera: true,
      voice: true,
      ...JSON.parse(localStorage.getItem(shelf)!),
    }
  } catch {
    return { camera: true, voice: true }
  }
}

export type Sensors = ReturnType<typeof useSensors>

/** This device's camera and microphone, and the switch between manual and automatic input. */
export function useSensors({
  table,
  shot,
  show,
  ready,
  watching,
  setError,
}: {
  table: Key
  shot?: Shot
  show: (shot: Shot) => void
  ready: Ready | null
  watching: boolean
  setError: (text: string) => void
}) {
  const [running, setRunning] = useState<Partial<Record<Kind, Sensor>>>({})
  const [look, setLook] = useState<Look>()
  const [words, setWords] = useState('')
  const [wish, setWish] = useState(remembered)
  const [busy, setBusy] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const live = useRef<Partial<Record<Kind, Sensor>>>({})
  // A permission prompt can stay open for long. Whoever touched the switch meanwhile has made the ticket void.
  const ticket = useRef({ camera: 0, voice: 0 })

  const stop = useCallback((kind: Kind) => {
    ticket.current[kind]++
    live.current[kind]?.stop()
    delete live.current[kind]
    setRunning({ ...live.current })
    if (kind === 'camera') setLook(undefined)
    else setWords('')
  }, [])
  useEffect(() => () => both.forEach(stop), [stop])

  async function start(kind: Kind) {
    stop(kind)
    const mine = ticket.current[kind]
    const current = () => ticket.current[kind] === mine
    const ended = () => current() && stop(kind)
    try {
      const sensor =
        kind === 'camera'
          ? await startCamera(
              table,
              video.current!,
              (l) => {
                if (l.error) setError(l.error)
                else if (current()) setLook(l)
              },
              ended,
            )
          : await startMicrophone(
              table,
              (n) => {
                if (n.error) setError(n.error)
                if (n.text && current()) setWords(n.text)
              },
              ended,
            )
      if (!current()) return sensor.stop()
      live.current[kind] = sensor
      setRunning({ ...live.current })
    } catch (e) {
      if (current()) setError((e as Error).message)
    }
  }

  const mode = async (body: { auto: boolean; agreed?: boolean; off?: Kind }) =>
    show(await call<Shot>(`/${table.id}/mode`, table, body))

  async function manual() {
    // The devices go off first, whether or not the computer answers.
    both.forEach(stop)
    setBusy(true)
    await mode({ auto: false }).catch((e) => setError(e.message))
    setBusy(false)
  }
  async function automatic(wanted: Wish, agreed = false) {
    setBusy(true)
    try {
      await mode({ auto: true, agreed })
      setWish(wanted)
      localStorage.setItem(shelf, JSON.stringify(wanted))
      const mine = { ...ticket.current }
      for (const kind of both)
        if (wanted[kind] && ticket.current[kind] === mine[kind])
          void start(kind)
    } catch (e) {
      setError((e as Error).message)
    }
    setBusy(false)
  }
  /** One of the two on or off, while the switch stands on Automatic. */
  async function toggle(kind: Kind) {
    const next = { ...wish, [kind]: !running[kind] }
    if (!running[kind]) {
      setWish(next)
      localStorage.setItem(shelf, JSON.stringify(next))
      return start(kind)
    }
    const other = kind === 'camera' ? 'voice' : 'camera'
    if (!running[other] && !shot?.live[other]) return manual()
    setWish(next)
    localStorage.setItem(shelf, JSON.stringify(next))
    stop(kind)
    await mode({ auto: true, off: kind }).catch((e) => setError(e.message))
  }

  // Somebody chose Manual on another device.
  const auto = shot?.auto
  useEffect(() => {
    if (auto === false) both.forEach(stop)
  }, [auto, stop])
  // The start was filled in by the camera, and nobody has switched to Manual since.
  const first = useRef(watching)
  useEffect(() => {
    if (!first.current || !auto) return
    first.current = false
    void start('camera')
  })

  const able = {
    camera: secure() && !!ready?.camera,
    voice: secure() && !!ready?.speech,
  }
  return {
    running,
    look,
    words,
    wish,
    able,
    busy,
    video,
    manual,
    automatic,
    toggle,
  }
}

/** The switch. Buttons rather than radios, because arrow keys should not turn on a camera. */
export function ModeSwitch({
  auto,
  busy,
  manual,
  automatic,
}: {
  auto: boolean
  busy?: boolean
  manual: () => void
  automatic: () => void
}) {
  return (
    <div
      className="mode-switch"
      role="group"
      aria-label="How moves are entered"
    >
      <button
        aria-pressed={!auto}
        aria-disabled={busy}
        onClick={() => auto && manual()}
      >
        <Hand size={18} aria-hidden="true" /> Manual
      </button>
      <button
        aria-pressed={auto}
        aria-disabled={busy}
        onClick={() => !auto && !busy && automatic()}
      >
        <Radio size={18} aria-hidden="true" /> Automatic
      </button>
    </div>
  )
}

export function ModeBar({
  shot: s,
  ready,
  sensors: x,
  settings,
}: {
  shot: Shot
  ready: Ready | null
  sensors: Sensors
  settings: () => void
}) {
  const any = both.some((k) => x.running[k] || s.live[k])
  return (
    <section className="mode-bar" aria-label="Input">
      <ModeSwitch
        auto={s.auto}
        busy={x.busy}
        manual={() => void x.manual()}
        automatic={() => {
          const wanted = {
            camera: x.wish.camera && x.able.camera,
            voice: x.wish.voice && x.able.voice,
          }
          if (s.agreed && (wanted.camera || wanted.voice))
            void x.automatic(wanted)
          else settings()
        }}
      />
      {s.auto &&
        both.map((kind) => {
          const here = !!x.running[kind]
          const on = here || s.live[kind]
          const Icon =
            kind === 'camera' ? (on ? Camera : CameraOff) : on ? Mic : MicOff
          const title =
            on && !here
              ? names[kind] + ' is on at another device'
              : names[kind] + (on ? ' is on' : ' is off')
          return (
            <button
              key={kind}
              className="sensor-toggle"
              role="switch"
              aria-checked={on}
              aria-label={names[kind]}
              title={title}
              disabled={(on && !here) || (!on && !x.able[kind])}
              onClick={() => void x.toggle(kind)}
            >
              <Icon size={18} aria-hidden="true" />
              <span>{on ? 'On' : 'Off'}</span>
            </button>
          )
        })}
      <button
        className="icon"
        aria-label="Camera and microphone settings"
        title="Camera and microphone settings"
        onClick={settings}
      >
        <Settings size={18} />
      </button>
      {s.auto && !any && !x.busy && ready && (
        <p role="status">
          Nothing is watching or listening right now. Turn the camera or
          microphone on, or go on by hand.
        </p>
      )}
    </section>
  )
}

function OnAir({
  on,
  saving,
  off,
}: {
  on: string[]
  saving?: boolean
  off: () => void
}) {
  if (!on.length) return null
  return (
    <div className="on-air" role="status">
      <i aria-hidden="true" />
      {on.join(' and ').replace(' M', ' m')} on{saving && ', saving'}
      <button onClick={off}>Turn off</button>
    </div>
  )
}

/** The red label, the camera picture, what differs from the log, and who is speaking. */
export function SensorViews({
  shot: s,
  sensors: x,
  fix,
  record,
}: {
  shot: Shot
  sensors: Sensors
  fix: (entry: Entry) => void
  record: (event: Happening) => void
}) {
  const { look, running } = x
  const [speaker, setSpeaker] = useState<number | null>(null)
  const say = (who: number | null) => {
    setSpeaker(who)
    running.voice?.send({ speaker: who })
  }
  useEffect(() => {
    if (!running.voice) setSpeaker(null)
  }, [running.voice])
  // Another device may hold the camera, and this screen still shows what it sees.
  const seen = look ?? (s.live.camera ? s.look : null)
  return (
    <>
      <OnAir
        on={both.filter((k) => running[k] || s.live[k]).map((k) => names[k])}
        saving={s.keep_media}
        off={() => void x.manual()}
      />
      <div
        className="camera-view panel"
        hidden={!running.camera && !(s.live.camera && seen)}
      >
        <div hidden={!running.camera}>
          <video ref={x.video} muted playsInline aria-label="Camera picture" />
          {look?.outline && (
            <svg
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <polygon
                points={look.outline.map((p) => p.join(',')).join(' ')}
              />
            </svg>
          )}
        </div>
        <p role="status">
          {!seen
            ? 'Looking for the island…'
            : !seen.found
              ? 'I cannot see the whole island. Move the camera back or higher.'
              : seen.other
                ? 'This does not look like the island in the log.'
                : !seen.compared
                  ? 'Comparing the table with the log…'
                  : seen.covered > 0.3
                    ? 'Part of the island is covered.'
                    : (seen.differences.length
                        ? 'I see the island'
                        : seen.waiting
                          ? 'Waiting to see the last move on the table'
                          : 'The table matches the log') +
                      (seen.dice.length === 2
                        ? `. The dice show ${seen.dice[0][0] + seen.dice[1][0]}`
                        : '') +
                      '.'}
        </p>
        {!!seen?.differences.length && (
          <ul className="differences" aria-label="Table and log differ">
            {seen.differences.slice(0, 6).map((d) => {
              const entry = s.log.find((e) => e.index === d.index)
              return (
                <li key={d.text}>
                  <span>{d.text}</span>
                  {entry && (
                    <button className="secondary" onClick={() => fix(entry)}>
                      Correct the log
                    </button>
                  )}
                  {d.event && (
                    <button
                      className="secondary"
                      onClick={() => record(d.event!)}
                    >
                      Add to the log
                    </button>
                  )}
                </li>
              )
            })}
            {seen.differences.length > 6 && (
              <li>And {seen.differences.length - 6} more.</li>
            )}
          </ul>
        )}
      </div>
      {running.voice && (
        <div className="panel who" role="group" aria-label="Who is speaking">
          <span>
            <Mic size={16} /> {x.words ? `“${x.words}”` : 'Listening'}
          </span>
          <button aria-pressed={speaker === null} onClick={() => say(null)}>
            Whose turn it is
          </button>
          {s.players.map((p, i) => (
            <button key={i} aria-pressed={speaker === i} onClick={() => say(i)}>
              {p}
            </button>
          ))}
        </div>
      )}
    </>
  )
}

function Insecure() {
  return (
    <p className="check">
      This browser allows a live camera and microphone only on a secure page.
      Use them on the computer itself, or set up a secure address as described
      in docs/table_mode.md. Photos of the island work without it.
    </p>
  )
}

export function SenseDialog({
  table,
  shot: s,
  ready,
  sensors: x,
  setError,
  close,
}: {
  table: Key
  shot: Shot
  ready: Ready | null
  sensors: Sensors
  setError: (e: string) => void
  close: () => void
}) {
  const [agreed, setAgreed] = useState(false)
  const [wish, setWish] = useState(x.wish)
  const consent = s.agreed || agreed
  const wanted = {
    camera: wish.camera && x.able.camera,
    voice: wish.voice && x.able.voice,
  }
  const why = {
    camera: ready && !ready.camera && 'The camera reader is not installed.',
    voice: ready?.speech
      ? `Speech goes through ${ready.speech}. It can mishear, so it asks before it records.`
      : ready && 'No speech recogniser is installed here.',
  }
  return (
    <Modal title="Camera and microphone" close={close}>
      <div className="grid gap-4">
        <p>
          Pictures and sound go only to the computer that runs Catan AI and are
          used on the spot. Nothing is saved unless you turn that on below.
        </p>
        {!secure() && <Insecure />}
        {s.agreed ? (
          <p>
            <b>Everyone at the table agreed.</b> Ask anybody who joins later.
          </p>
        ) : (
          <label className="mine">
            <input
              type="checkbox"
              checked={agreed}
              onChange={(e) => setAgreed(e.target.checked)}
            />
            Everyone at the table agrees to this
          </label>
        )}
        {!s.auto && (
          <>
            {both.map((kind) => (
              <div key={kind}>
                <label className="mine">
                  <input
                    type="checkbox"
                    disabled={!x.able[kind]}
                    checked={wanted[kind]}
                    onChange={(e) =>
                      setWish({ ...wish, [kind]: e.target.checked })
                    }
                  />
                  {kind === 'camera' ? 'Use the camera' : 'Use the microphone'}
                </label>
                {why[kind] && <small>{why[kind]}</small>}
              </div>
            ))}
            <button
              className="primary"
              disabled={!consent || !(wanted.camera || wanted.voice)}
              onClick={() => (close(), void x.automatic(wanted, agreed))}
            >
              <Radio /> Switch to Automatic
            </button>
            <small>
              You can switch back to Manual at any moment. The game stays as it
              is.
            </small>
          </>
        )}
        <label className="mine">
          <input
            type="checkbox"
            disabled={!consent && !s.keep_media}
            checked={s.keep_media}
            onChange={(e) =>
              void call(`/${table.id}/media`, table, {
                keep: e.target.checked,
              }).catch((x) => setError(x.message))
            }
          />
          Save photos and recordings on that computer, to measure how well this
          works
        </label>
      </div>
    </Modal>
  )
}

/** Fill in the island with a live camera, for computers that take no photos. */
export function SetupCamera({
  agreed,
  setAgreed,
  busy,
  on,
  setOn,
  read,
  setError,
}: {
  agreed: boolean
  setAgreed: (yes: boolean) => void
  busy: boolean
  on: boolean
  setOn: (on: boolean) => void
  read: (picture: Blob) => void
  setError: (e: string) => void
}) {
  const video = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    if (!on) return
    const screen = video.current!
    let stream: MediaStream | undefined
    let gone = false
    openCamera(screen)
      .then((s) => {
        if (gone) return closeCamera(s, screen)
        stream = s
        s.getTracks().forEach((t) =>
          t.addEventListener('ended', () => setOn(false)),
        )
      })
      .catch((e) => {
        if (gone) return
        setError(e.message)
        setOn(false)
      })
    return () => {
      gone = true
      if (stream) closeCamera(stream, screen)
    }
  }, [on, setOn, setError])
  if (!secure()) return null
  return (
    <div className="setup-camera">
      <label className="mine">
        <input
          type="checkbox"
          checked={agreed}
          onChange={(e) => {
            setAgreed(e.target.checked)
            if (!e.target.checked) setOn(false)
          }}
        />
        Everyone at the table agrees to a live camera and microphone
      </label>
      {on && <OnAir on={['Camera']} off={() => setOn(false)} />}
      <video
        ref={video}
        hidden={!on}
        muted
        playsInline
        aria-label="Camera picture"
      />
      <div className="photo-row">
        {on && (
          <button
            className="primary"
            disabled={busy}
            onClick={() =>
              void grab(video.current!, document.createElement('canvas')).then(
                (picture) =>
                  picture
                    ? read(picture)
                    : setError('The camera has no picture yet.'),
              )
            }
          >
            <Camera size={18} /> Read this picture
          </button>
        )}
        <button
          className="secondary"
          disabled={!agreed}
          onClick={() => setOn(!on)}
        >
          {on ? <CameraOff size={18} /> : <Camera size={18} />}
          {on ? 'Turn the camera off' : 'Use the live camera'}
        </button>
      </div>
    </div>
  )
}
