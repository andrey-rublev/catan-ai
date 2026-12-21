import { createContext, useState, useEffect } from 'react'
import { Modal } from './Modal'
import { colors, names } from './types'

const defaults = { delay: 550, motion: 'full', sound: false, palette: false, confirm: false }
export type Preferences = typeof defaults
export const Settings = createContext(defaults)
const key = 'tidehold:settings'

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(key) || '{}')
    return {
      delay: [150, 550, 1100].includes(saved.delay) ? saved.delay : defaults.delay,
      motion: ['full', 'light', 'off'].includes(saved.motion) ? saved.motion : defaults.motion,
      sound: saved.sound === true,
      palette: saved.palette === true,
      confirm: saved.confirm === true,
    }
  } catch {
    return defaults
  }
}

export function usePreferences() {
  const [value, set] = useState(load)
  function change(next: Preferences) {
    set(next)
    localStorage.setItem(key, JSON.stringify(next))
  }
  return [value, change] as const
}

let audio: AudioContext | undefined
export function chime(hz: number) {
  if (!window.AudioContext) return
  audio ??= new AudioContext()
  if (audio.state === 'suspended') void audio.resume()
  const tone = audio.createOscillator(),
    volume = audio.createGain()
  const now = audio.currentTime
  tone.frequency.value = hz
  volume.gain.setValueAtTime(0, now)
  volume.gain.linearRampToValueAtTime(0.07, now + 0.008)
  volume.gain.exponentialRampToValueAtTime(0.0001, now + 0.18)
  tone.connect(volume).connect(audio.destination)
  tone.start()
  tone.stop(now + 0.2)
}

export function PreferencesDialog({
  value,
  change,
  close,
}: {
  value: Preferences
  change: (next: Preferences) => void
  close: () => void
}) {
  return (
    <Modal title="Settings" close={close}>
      <div className="preferences">
        <label>
          AI move speed
          <select
            className="entry"
            value={value.delay}
            onChange={(e) => change({ ...value, delay: Number(e.target.value) })}
          >
            <option value={150}>Fast · 0.15 s</option>
            <option value={550}>Normal · 0.55 s</option>
            <option value={1100}>Relaxed · 1.1 s</option>
          </select>
        </label>
        <label>
          Animations
          <select
            className="entry"
            value={value.motion}
            onChange={(e) => change({ ...value, motion: e.target.value })}
          >
            <option value="full">Full</option>
            <option value="light">Subtle</option>
            <option value="off">Off</option>
          </select>
        </label>
        <small>Your device’s reduced motion setting always takes priority.</small>
        {(
          [
            ['sound', 'Sound effects'],
            ['palette', 'Colour-blind friendly palette'],
            ['confirm', 'Confirm end turn with resources'],
          ] as const
        ).map(([field, title]) => (
          <button
            key={field}
            className="toggle"
            role="switch"
            aria-checked={value[field]}
            onClick={() => {
              change({ ...value, [field]: !value[field] })
              if (field === 'sound' && !value.sound) chime(660)
            }}
          >
            {title}
            <span />
          </button>
        ))}
        <div className="swatches">
          {names.map((name, i) => (
            <span key={name}>
              <i className="dot" style={{ background: colors[i] }} />
              {name}
            </span>
          ))}
        </div>
      </div>
    </Modal>
  )
}

type Stats = {
  games: number
  wins: number
  average_vp: number
  longest_win_streak: number
  rating: number
  difficulties: Record<string, { games: number; wins: number; win_rate: number }>
}
export function Profile({ close }: { close: () => void }) {
  const [data, setData] = useState<Stats>()
  const [error, setError] = useState(false)
  useEffect(() => {
    const stop = new AbortController()
    fetch('/api/profile', { signal: stop.signal })
      .then((r) => {
        if (!r.ok) throw Error()
        return r.json()
      })
      .then(setData)
      .catch(() => {
        if (!stop.signal.aborted) setError(true)
      })
    return () => stop.abort()
  }, [])
  return (
    <Modal title="Player profile" close={close}>
      {error ? (
        <p role="alert">Couldn’t read the local archive.</p>
      ) : !data ? (
        <p>Reading results…</p>
      ) : (
        <>
          <div className="rating">
            <span>Local rating</span>
            <strong>{data.rating}</strong>
          </div>
          <dl className="totals">
            {Object.entries({
              Games: data.games,
              Wins: data.wins,
              'Avg VP': data.games ? data.average_vp : '—',
              'Best streak': data.longest_win_streak,
            }).map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <table className="ladder" aria-label="Results by difficulty">
            <thead>
              <tr>
                <th>Level</th>
                <th>Games</th>
                <th>Wins</th>
                <th>Win rate</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.difficulties).map(([level, row]) => (
                <tr key={level}>
                  <th scope="row">{level}</th>
                  <td>{row.games}</td>
                  <td>{row.wins}</td>
                  <td>{row.games ? row.win_rate + '%' : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!data.games && (
            <p className="mt-4">Finish a solo game against AI to see your first result here.</p>
          )}
          <small className="mt-4">
            Solo games on this server count at the strongest AI level played. Specialist bots count
            as Medium. Rating starts at 1,000. Wins add 8, 16 or 24 points from Easy to Hard. Losses
            subtract 24, 16 or 8.
          </small>
        </>
      )}
    </Modal>
  )
}
