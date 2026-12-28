import { useEffect, useState } from 'react'
import { ArrowRight, CirclePlay, Trash2 } from 'lucide-react'
import { Modal } from './Modal'
import { levels, type Session } from './types'

type Game = {
  id: string
  seat: number | null
  played: string
  turn: number
  seats: string[]
  points: number[]
}

const PREFIX = 'game:'

/** Every seat this browser ever took, by game. */
function sessions(): Record<string, Session> {
  const found: Record<string, Session> = {}
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(PREFIX)) continue
    try {
      const session = JSON.parse(localStorage.getItem(key)!) as Session
      if (session.id && Object.keys(session.tokens).length) found[session.id] = session
    } catch {
      // Not a game this version can open.
    }
  }
  return found
}

const token = (session: Session) => Object.keys(session.tokens)[0]

async function ask(path: string, body: unknown) {
  const r = await fetch('/api/games/' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok) throw Error()
  return r.json()
}

const when = (game: Game) =>
  new Date(game.played).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })

function rivals(game: Game) {
  const others = game.seats.filter((_, i) => i !== game.seat)
  const kinds = [...new Set(others)].map((kind) => {
    const n = others.filter((other) => other === kind).length
    return (n > 1 ? n + ' × ' : '') + (levels[kind] ?? kind).split(' · ')[0]
  })
  return (game.seat === null ? 'Watching ' : 'Against ') + kinds.join(', ')
}

function score(game: Game) {
  const turn = game.turn ? 'Turn ' + game.turn : 'Setup'
  if (game.seat === null) return turn
  const best = Math.max(...game.points.filter((_, i) => i !== game.seat))
  return `${turn} · you ${game.points[game.seat]}, best rival ${best}`
}

/** Games left before the end. They stay on this computer until they are finished or deleted. */
export function Unfinished({ enter }: { enter: (session: Session) => void }) {
  const [games, setGames] = useState<Game[]>([])
  const [all, setAll] = useState(false)
  const [doomed, setDoomed] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    const known = Object.entries(sessions()).map(([id, session]) => [id, token(session)])
    if (known.length)
      ask('unfinished', { games: Object.fromEntries(known.slice(-2000)) })
        .then((list) => live && setGames(list))
        .catch(() => {})
    return () => {
      live = false
    }
  }, [])
  function resume(id: string) {
    const session = sessions()[id]
    if (session) enter(session)
  }
  async function remove(id: string) {
    try {
      await ask(id + '/delete', { token: token(sessions()[id]) })
      localStorage.removeItem(PREFIX + id)
      const rest = games.filter((game) => game.id !== id)
      setGames(rest)
      setError('')
      if (!rest.length) setAll(false)
    } catch {
      setError('Could not delete this game.')
    }
    setDoomed('')
  }
  if (!games.length) return null
  const [last] = games
  return (
    <section className="unfinished" aria-label="Unfinished games">
      <button className="secondary resume" onClick={() => resume(last.id)}>
        <CirclePlay size={24} aria-hidden="true" />
        <span>
          <b>Continue your last game</b>
          <small>{rivals(last)}</small>
          <small>{score(last)}</small>
        </span>
        <ArrowRight size={19} aria-hidden="true" />
      </button>
      <button className="guide-link" onClick={() => setAll(true)}>
        {games.length > 1 ? `All ${games.length} unfinished games` : 'Manage unfinished games'}
      </button>
      {all && (
        <Modal
          title="Unfinished games"
          close={() => {
            setAll(false)
            setDoomed('')
            setError('')
          }}
        >
          <div className="library">
            {error && <p role="alert">{error}</p>}
            {games.map((game) => (
              <div className="record" key={game.id}>
                <button onClick={() => resume(game.id)}>
                  <CirclePlay size={18} aria-hidden="true" />
                  <span>
                    {rivals(game)}
                    <small>{score(game)}</small>
                    <small>{when(game)}</small>
                  </span>
                </button>
                {!sessions()[game.id]?.guest && (
                  <button
                    className="export"
                    aria-label={
                      (doomed === game.id ? 'Really delete' : 'Delete') +
                      ` the game from ${when(game)}`
                    }
                    onClick={() => (doomed === game.id ? remove(game.id) : setDoomed(game.id))}
                  >
                    <Trash2 size={16} aria-hidden="true" />
                    {doomed === game.id ? 'Really delete?' : 'Delete'}
                  </button>
                )}
              </div>
            ))}
          </div>
        </Modal>
      )}
    </section>
  )
}
