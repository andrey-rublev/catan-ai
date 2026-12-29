import { createContext, useState, useEffect } from 'react'
import { unlockAudio, useAudio } from './audio'
import { Modal } from './Modal'
import { Habits } from './Habits'
import { colors, names } from './types'

const defaults = {
  delay: 550,
  motion: 'full',
  motionChosen: false,
  sound: false,
  volume: 55,
  palette: false,
  contrast: false,
  textSize: 100,
  confirm: false,
}
export type Preferences = typeof defaults
export const Settings = createContext(defaults)
const key = 'tidehold:settings'

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(key) || '{}')
    return {
      delay: [150, 550, 1100].includes(saved.delay) ? saved.delay : defaults.delay,
      motion: ['full', 'quick', 'light', 'off'].includes(saved.motion)
        ? saved.motion
        : defaults.motion,
      motionChosen: saved.motionChosen === true || ['quick', 'light', 'off'].includes(saved.motion),
      volume:
        Number.isInteger(saved.volume) && saved.volume >= 0 && saved.volume <= 100
          ? saved.volume
          : defaults.volume,
      sound: saved.sound === true,
      palette: saved.palette === true,
      contrast: saved.contrast === true,
      textSize: [100, 115, 130].includes(saved.textSize)
        ? Number(saved.textSize)
        : defaults.textSize,
      confirm: saved.confirm === true,
    }
  } catch {
    return defaults
  }
}

export function usePreferences() {
  const [saved, set] = useState(load)
  const [reduced, setReduced] = useState(
    () => matchMedia('(prefers-reduced-motion: reduce)').matches,
  )
  useEffect(() => {
    const media = matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => setReduced(media.matches)
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])
  useEffect(() => {
    document.documentElement.style.fontSize = saved.textSize + '%'
  }, [saved.textSize])
  useAudio(saved.sound, saved.volume)
  function change(next: Preferences) {
    const settings = next.motionChosen ? next : { ...next, motion: saved.motion }
    set(settings)
    localStorage.setItem(key, JSON.stringify(settings))
  }
  const value = reduced && !saved.motionChosen ? { ...saved, motion: 'off' } : saved
  return [value, change] as const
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
            onChange={(e) => change({ ...value, motion: e.target.value, motionChosen: true })}
          >
            <option value="full">Full</option>
            <option value="quick">Quick</option>
            <option value="light" hidden>
              Quick
            </option>
            <option value="off">Off</option>
          </select>
        </label>
        <small>
          The AI move speed also sets how long its moves are shown. Reduced motion turns animations off
          until you choose a speed.
        </small>
        <button
          className="toggle"
          role="switch"
          aria-checked={value.sound}
          onClick={(event) => {
            if (!value.sound) unlockAudio(event.nativeEvent, value.volume)
            change({ ...value, sound: !value.sound })
          }}
        >
          Sound effects
          <span />
        </button>
        <label>
          Volume <span className="float-right">{value.volume}%</span>
          <input
            type="range"
            aria-label="Volume"
            className="w-full accent-[#14536b]"
            min="0"
            max="100"
            value={value.volume}
            onChange={(e) => change({ ...value, volume: Number(e.target.value) })}
          />
        </label>
        <label>
          Colour vision
          <select
            className="entry"
            value={value.palette ? 'safe' : 'standard'}
            onChange={(e) => change({ ...value, palette: e.target.value === 'safe' })}
          >
            <option value="standard">Standard</option>
            <option value="safe">Colour-blind safe</option>
          </select>
        </label>
        <label>
          Text size
          <select
            className="entry"
            value={value.textSize}
            onChange={(e) => change({ ...value, textSize: Number(e.target.value) })}
          >
            {[100, 115, 130].map((n) => (
              <option key={n} value={n}>
                {n}%
              </option>
            ))}
          </select>
        </label>
        {(
          [
            ['contrast', 'High contrast'],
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
  puzzles?: { solved: number }
  games: number
  wins: number
  average_vp: number
  longest_win_streak: number
  rating: number
  difficulties: Record<string, { games: number; wins: number; win_rate: number }>
}
export function Profile({
  close,
  practice,
}: {
  close: () => void
  practice: (theme: string) => void
}) {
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
        <div className="profile-grid">
          <div>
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
                'Puzzles solved': data.puzzles?.solved ?? 0,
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
              <p className="mt-2">Finish a solo game to see your first result.</p>
            )}
            <details className="guide mt-4">
              <summary>How ratings work</summary>
              <small>
                Solo games on this server count at the strongest AI level played. Specialist bots
                count as Medium. Rating starts at 1,000. Wins add 8, 16 or 24 points against Easy,
                Medium or Hard. Losses subtract 24, 16 or 8. A win against
                Expert adds 28 and a loss subtracts 8.
              </small>
            </details>
          </div>
          <Habits practice={practice} />
        </div>
      )}
    </Modal>
  )
}
