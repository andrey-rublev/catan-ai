import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  BookOpen,
  Settings2,
  UserRound,
  GraduationCap,
  Puzzle,
  Compass,
  History,
  ChevronDown,
  Dices,
  Eye,
  Gamepad2,
  Link2,
  LogOut,
  RefreshCw,
  UsersRound,
} from 'lucide-react'
import '@fontsource-variable/nunito-sans'
import '@fontsource-variable/fraunces'
import './style.css'
import './coach.css'
import './play.css'
import './feel.css'
import './access.css'
import { Settings, PreferencesDialog, Profile, usePreferences } from './Preferences'
import { type Guide, useTutorial } from './Tutorial'
import { Library, Replay, type Archive } from './History'
import { Board } from './Board'
import { OpenMistakes } from './Mistakes'
import { Puzzles } from './Puzzles'
import { Unfinished } from './Unfinished'
import { Table } from './Table'
import { colors, levels, names, post, type Session, type Setup, type BoardData } from './types'
import { initial, loadLineup, randomSeed, rematch, saveLineup, type Island } from './setup'

import { Reference, RuleTopic } from './Rules'
import { Modal } from './Modal'

function Help({ close, guide, lobby }: { close: () => void; guide?: Guide; lobby: boolean }) {
  return (
    <Modal title="How to play" close={close}>
      <div className="guide grid gap-3">
        {guide && (
          <div className="flex gap-2">
            <button
              className="primary"
              onClick={() => {
                guide.show(guide.step, !guide.active)
                close()
              }}
            >
              <GraduationCap />
              {guide.active ? 'Skip tutorial' : guide.step ? 'Resume tutorial' : 'Start tutorial'}
            </button>
            {guide.step > 0 && (
              <button
                className="secondary"
                onClick={() => {
                  guide.show(0)
                  close()
                }}
              >
                Restart
              </button>
            )}
          </div>
        )}
        {guide && lobby && (
          <small>Choose Start game to play with the tutorial on your island.</small>
        )}
        <h3>Quick reference</h3>
        <Reference />
        <p>
          <b>Keyboard controls.</b> Press ? for shortcuts. Tab to the island, then use the arrow
          keys to explore legal sites. Page Up and Page Down cycle through every option. Home and
          End jump to the first and last sites. Enter or Space confirms a move. Escape cancels a
          build or closes a menu.
        </p>
        <p>
          <b>Settle the island.</b> Place a settlement on a highlighted corner, then connect a road.
          Everyone places twice, in reverse order the second time. Your second site gives you
          starting resources.
        </p>
        <p>
          <b>Hidden land.</b> Some islands have clouds. The first road to reach a corner of a hidden tile
          uncovers it, and whoever built the road takes one card of it.
        </p>
        <p>
          <b>Roll to produce.</b> Every matching tile pays nearby settlements one card and cities
          two. More dots mean better odds. Forests give wood, hills give brick, pastures give sheep,
          fields give wheat and mountains give ore.
        </p>
        <RuleTopic topic="discard" />
        <p>
          <b>Move the robber.</b> The player who rolled seven moves the robber to block production
          on a new tile and steals a random card from a neighbor if possible.
        </p>
        <p>
          <b>Build and trade.</b> Extend roads to reach new sites. Leave at least one empty corner
          between buildings. Bank trades cost four cards of a kind. Harbors reduce that to three, or
          two for the pictured resource.
        </p>
        <RuleTopic topic="player_trade" />
        <p>
          <b>Changed your mind?</b> When you are the only person at the table, you can take back
          builds, bank trades and other moves that showed you nothing new. Dice, drawn cards, stolen
          cards and offers stay as they are.
        </p>
        <RuleTopic topic="end_turn" />
        <p>
          <b>Development cards</b> can be played once per turn starting the turn after purchase.
          Knights move the robber. Road Building gives two roads, Year of Plenty gives two resources
          and Monopoly collects one resource type from everyone.
        </p>
        <p>
          <b>Earn 2 extra points</b> for the longest continuous road (at least five segments) or
          largest army (at least three knights). Beat the holder to claim an award.
        </p>
      </div>
    </Modal>
  )
}

const choices: Record<string, string> = {
  you: 'You',
  local: 'Local human',
  remote: 'Invite friend',
  ...Object.fromEntries(Object.entries(levels).filter(([id]) => id !== 'human')),
}
const focus = (note: HTMLElement | null) => note?.focus()

function Lobby({
  puzzles,
  enter,
  guide,
  delay,
  island,
}: {
  island?: Island
  puzzles: () => void
  enter: (session: Session) => void
  guide: Guide
  delay: number
}) {
  const [last] = useState(() => loadLineup(Object.keys(choices)))
  const [count, setCount] = useState(last.count),
    [watch, setWatch] = useState(last.watch)
  const [roles, setRoles] = useState(last.roles),
    [palette, setPalette] = useState(last.palette)
  const [seed, setSeed] = useState(() => String(island?.seed ?? randomSeed())),
    [touch, setTouch] = useState(island?.touch ?? last.touch)
  const [map, setMap] = useState(island ? (island.map ?? '') : last.map)
  const [maps, setMaps] = useState<{ id: string; title: string; about: string }[]>([])
  const [board, setBoard] = useState<BoardData>(),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const [trades, setTrades] = useState(last.trades)
  const [botGuide, setGuide] = useState(false)
  const [retry, setRetry] = useState(0)
  const seats = roles.slice(0, count)
  const hot = seats.includes('local')
  const hard = seats.includes('neural') || seats.includes('expert')
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState(last.model)
  useEffect(() => {
    if (!hard) return
    const stop = new AbortController()
    fetch('/api/checkpoints', { signal: stop.signal })
      .then((r) => r.json())
      .then((list: string[]) => {
        if (stop.signal.aborted) return
        setModels(list)
        setModel((m) => (list.includes(m) ? m : ''))
      })
      .catch(() => {
        if (!stop.signal.aborted) setModels([])
      })
    return () => stop.abort()
  }, [hard])
  useEffect(() => {
    let live = true
    fetch('/api/islands')
      .then((r) => r.json())
      .then((list: typeof maps) => {
        if (!live) return
        setMaps(list)
        setMap((m) => (list.some((x) => x.id === m) ? m : ''))
      })
      .catch(() => live && setMap(''))
    return () => {
      live = false
    }
  }, [])
  useEffect(() => {
    const stop = new AbortController()
    setBoard(undefined)
    setError('')
    if (seed)
      fetch(
        '/api/board?seed=' + seed + '&separate_red=' + !touch + (map ? '&island=' + map : ''),
        { signal: stop.signal },
      )
        .then((r) => r.json())
        .then((data) => {
          if (!stop.signal.aborted) setBoard(data)
        })
        .catch(() => {
          if (!stop.signal.aborted) setError('The game server is unavailable.')
        })
    return () => stop.abort()
  }, [seed, touch, map, retry])
  function assign(i: number, role: string) {
    const next = [...roles],
      self = next.indexOf('you')
    if (role === 'you') next[self] = next[i]
    else if (next[i] === 'you') next[(i + 1) % count] = 'you'
    next[i] = role
    setRoles(next)
  }
  async function start() {
    setBusy(true)
    try {
      const setup: Setup = {
        seats: seats.map((r) => (['you', 'local', 'remote'].includes(r) ? 'human' : r)),
        remote: seats.flatMap((v, i) => (v === 'remote' ? [i] : [])),
        colors: palette,
        delay_ms: delay,
        seed: Number(seed),
        separate_red: !touch,
        island: map || null,
        player_trades: trades,
        checkpoint: hard && model ? model : null,
      }
      const game = await post('games', setup)
      saveLineup({ count, watch, roles, palette, touch, trades, model, map })
      enter({ ...game, setup })
    } catch (e) {
      setError(String(e))
      setBusy(false)
    }
  }
  return (
    <main className="lobby">
      <section className="map" aria-label="Board preview">
        {board ? (
          <Board board={board} />
        ) : (
          <div className="loading">{seed ? 'Loading island…' : 'Enter a board seed'}</div>
        )}
        <div className="map-actions">
          {!watch && (
            <button
              className="glass guided"
              aria-pressed={guide.active}
              onClick={() => guide.show(guide.step, !guide.active)}
            >
              <GraduationCap size={19} />
              {guide.active ? 'Tutorial on' : guide.step ? 'Resume tutorial' : 'Guided game'}
            </button>
          )}
          <button className="glass shuffle" onClick={() => setSeed(String(randomSeed()))}>
            <RefreshCw size={16} />
            Shuffle board
          </button>
        </div>
      </section>
      <section className="paper setup">
        <div className="lobby-heading">
          <h1>New game</h1>
          <button className="secondary" onClick={puzzles}>
            <Puzzle size={17} /> Puzzles
          </button>
        </div>
        <Unfinished enter={enter} />
        {island && Number(seed) === island.seed &&
          touch === island.touch &&
          map === (island.map ?? '') && (
          <p className="muted mb-3" tabIndex={-1} ref={focus}>
            This is the island from your replay, with new dice and cards.
          </p>
        )}
        <div className="tabs" role="group" aria-label="Game mode">
          {['Play game', 'Hot-seat', 'Watch AI'].map((mode, i) => (
            <button
              key={mode}
              aria-pressed={i === (watch ? 2 : hot ? 1 : 0)}
              onClick={() => {
                if (i === (watch ? 2 : hot ? 1 : 0)) return
                setWatch(i === 2)
                if (i === 2) setRoles(initial.map(() => 'heuristic'))
                else if (i === 1 && !hot)
                  setRoles([
                    'you',
                    'local',
                    ...roles.slice(2).map((r) => (r === 'you' ? 'heuristic' : r)),
                  ])
                else if (i === 0)
                  setRoles(watch ? initial : roles.map((r) => (r === 'local' ? 'heuristic' : r)))
              }}
            >
              {[<Gamepad2 key="play" />, <UsersRound key="share" />, <Eye key="watch" />][i]}
              {mode}
            </button>
          ))}
        </div>
        <div className="flex items-center justify-between">
          <h3>
            <UsersRound />
            Players
          </h3>
          <button className="guide-link" onClick={() => setGuide(true)}>
            Meet the bots
          </button>
          <div className="count" role="group" aria-label="Number of players">
            {[2, 3, 4].map((n) => (
              <button
                key={n}
                aria-label={n + ' players'}
                aria-pressed={n === count}
                onClick={() => {
                  if (!watch && roles.indexOf('you') >= n) assign(0, 'you')
                  setCount(n)
                }}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
        {hot && <small>Add more people with Local human.</small>}
        <div className="seats">
          {seats.map((role, i) => (
            <div key={i} className="seat">
              <label className="color">
                <svg width="30" height="34" viewBox="0 0 32 38" aria-hidden="true">
                  <path
                    d="M9 15a8 8 0 1 1 14 0l-2 2q0 5 5 10 4 1 3 6-13 5-26 0-1-5 3-6 5-5 5-10Z"
                    fill={colors[palette[i]]}
                    stroke="#142d4050"
                    strokeWidth="1.5"
                  />
                  <path
                    d="M12 10q0-4 4-4"
                    stroke="white"
                    strokeLinecap="round"
                    strokeWidth="2.4"
                    opacity=".7"
                  />
                  <path
                    d="M6 27q10 4 20 0M10 16q6 2 12 0"
                    stroke="#20265242"
                    strokeWidth="2"
                    fill="none"
                  />
                </svg>
                {names[palette[i]]}
                <ChevronDown size={15} />
                <select
                  aria-label={'Seat ' + (i + 1) + ' color'}
                  value={palette[i]}
                  onChange={(e) => {
                    const value = Number(e.target.value)
                    setPalette(
                      palette.map((c) => (c === value ? palette[i] : c === palette[i] ? value : c)),
                    )
                  }}
                >
                  {names.map((name, n) => (
                    <option key={n} value={n}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="select" title={choices[role]}>
                <span className="wrapped" aria-hidden="true">
                  {choices[role]}
                </span>
                <select
                  aria-label={'Seat ' + (i + 1) + ' player'}
                  value={role}
                  onChange={(e) => assign(i, e.target.value)}
                >
                  {Object.entries(choices)
                    .filter(([k]) => !watch || k in levels)
                    .map(([k, v]) => (
                      <option value={k} key={k}>
                        {v}
                      </option>
                    ))}
                </select>
                <ChevronDown size={16} />
              </label>
            </div>
          ))}
        </div>
        {hard && (
          <div className="grid gap-2 min-w-0">
            {!map && count === 4 && models.length > 0 && (
              <label>
                Hard AI model
                <select className="entry" value={model} onChange={(e) => setModel(e.target.value)}>
                  <option value="">Automatic · default Hard AI</option>
                  {models.map((path) => (
                    <option key={path} value={path}>
                      {path.replace(/^checkpoints\//, '')}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <small>
              {map
                ? 'Hard and Expert only know the standard island. Medium AI will play instead.'
                : count !== 4
                ? 'Hard and Expert need four seats. Medium AI will play instead.'
                : !model && !models.some((p) => p.endsWith('/best.pt'))
                  ? 'Automatic uses portable Hard when available. Check Players for the active AI.'
                  : 'Search depends on the model. Medium takes over if the model cannot play.'}
            </small>
          </div>
        )}
        <div className="settings">
          {maps.length > 0 && (
            <div className="island-choice">
              <div className="flex items-center justify-between gap-3">
                <label htmlFor="island">Island</label>
                <select
                  id="island"
                  className="entry"
                  value={map}
                  aria-describedby="about-island"
                  onChange={(e) => setMap(e.target.value)}
                >
                  <option value="">Standard</option>
                  {maps.map(({ id, title }) => (
                    <option key={id} value={id}>
                      {title}
                    </option>
                  ))}
                </select>
              </div>
              {map && (
                <small id="about-island">{maps.find(({ id }) => id === map)?.about}</small>
              )}
            </div>
          )}
          <div className="flex items-center justify-between">
            <label htmlFor="seed">Board seed</label>
            <div className="seed">
              <input
                id="seed"
                inputMode="numeric"
                value={seed}
                onChange={(e) => setSeed(e.target.value.replace(/\D/g, '').slice(0, 12))}
              />
              <button aria-label="Random seed" onClick={() => setSeed(String(randomSeed()))}>
                <Dices size={20} />
              </button>
            </div>
          </div>
          <button
            role="switch"
            aria-checked={trades}
            onClick={() => setTrades(!trades)}
            className="toggle"
          >
            Player trading <span />
          </button>
          <button
            role="switch"
            aria-checked={touch}
            onClick={() => setTouch(!touch)}
            className="toggle"
          >
            Allow 6s and 8s to touch
            <span />
          </button>
        </div>
        {botGuide && (
          <Modal title="Meet the bots" close={() => setGuide(false)}>
            <dl className="bot-guide">
              {Object.entries({
                random: 'Picks legal moves at random.',
                heuristic: 'Balances expansion, upgrades and trades.',
                neural: 'The default Hard AI plans builds and negotiates trades with four seats.',
                expert:
                  'Hard, but it thinks longer about its own trade offers. Stronger than Hard when player trades are on. Needs four seats.',
                city: 'Saves wheat and ore for city upgrades.',
                road: 'Extends routes to claim Longest Road.',
                army: 'Buys cards to race for Largest Army.',
                port: 'Settles near harbors for cheaper bank trades.',
                raider: 'Plays knights early and targets the leader.',
              }).map(([id, desc]) => (
                <div key={id}>
                  <dt>{levels[id]}</dt>
                  <dd>{desc}</dd>
                </div>
              ))}
            </dl>
            <p className="muted mt-3">
              With player trading off, you can still trade with the bank.
            </p>
          </Modal>
        )}
        {error && <button onClick={() => setRetry(retry + 1)}>{error} Retry</button>}
        <button className="primary" disabled={!board || busy} onClick={start}>
          {busy ? 'Preparing island…' : watch ? 'Watch game' : 'Start game'}
          <ArrowRight />
        </button>
        <a className="real-table" href="/table">
          Playing with a real set? Get advice at the table
        </a>
        <a className="real-table" href="/coach">
          Playing on screen? Get the three best moves
        </a>
      </section>
    </main>
  )
}

function App() {
  const guide = useTutorial()
  const [prefs, change] = usePreferences()
  const [shortcuts, setShortcuts] = useState(false)
  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if (
        event.ctrlKey ||
        event.metaKey ||
        event.altKey ||
        event.isComposing ||
        event.repeat ||
        (event.target instanceof Element &&
          event.target.closest('input,textarea,select,[contenteditable],[role=textbox]'))
      )
        return
      if (event.key === '?') {
        event.preventDefault()
        setShortcuts((shown) => !shown)
      }
    }
    document.addEventListener('keydown', shortcut)
    return () => document.removeEventListener('keydown', shortcut)
  }, [])
  const [settings, setSettings] = useState(false)
  const [puzzles, setPuzzles] = useState<{ theme?: string }>()
  const [profile, setProfile] = useState(false)
  const [session, setSession] = useState<Session | null>(() =>
    JSON.parse(localStorage.getItem('game:' + location.hash.slice(1)) || 'null'),
  )
  const [help, setHelp] = useState(false),
    [join, setJoin] = useState(location.hash.startsWith('#join='))
  const [code, setCode] = useState(location.hash.slice(6)),
    [error, setError] = useState('')
  const [library, setLibrary] = useState(false)
  const [coach, setCoach] = useState(false)
  const [replay, setReplay] = useState<{ data: Archive; index: number }>()
  const [island, setIsland] = useState<Island>()
  function open(data: Archive, index = 0) {
    setLibrary(false)
    setReplay({ data, index })
    window.scrollTo(0, 0)
  }
  const [leave, setLeave] = useState(false)
  function enter(game: Session) {
    localStorage.setItem('game:' + game.id, JSON.stringify(game))
    history.replaceState(null, '', '#' + game.id)
    setJoin(false)
    window.scrollTo(0, 0)
    setSession(game)
  }
  async function again(setup: Setup, sameIsland: boolean) {
    const next = rematch(setup, sameIsland, prefs.delay)
    enter({ ...(await post('games', next)), setup: next })
  }
  function exit() {
    history.replaceState(null, '', location.pathname)
    window.scrollTo(0, 0)
    setCoach(false)
    setPuzzles(undefined)
    setSession(null)
    setReplay(undefined)
    setIsland(undefined)
    setLeave(false)
  }
  return (
    <Settings.Provider value={prefs}>
      <div
        data-contrast={prefs.contrast}
        data-size={prefs.textSize}
        data-motion={prefs.motion}
        data-palette={prefs.palette ? 'accessible' : 'standard'}
      >
        <header>
          <div className="brand">
            <img src="/crest.svg" alt="" />
            Catan AI
          </div>
          <div className="flex items-center gap-3">
            {!session && !replay && !puzzles && (
              <>
                <button
                  className="help"
                  aria-label="Player profile"
                  title="Player profile"
                  onClick={() => setProfile(true)}
                >
                  <UserRound size={19} />
                  <span>Profile</span>
                </button>
                <button className="help" aria-label="Game history" onClick={() => setLibrary(true)}>
                  <History size={19} />
                  <span>History</span>
                </button>
              </>
            )}
            {!replay && session && Object.values(session.tokens).some((x) => x !== null) && (
              <button
                className="glass coach-toggle"
                aria-label="Coach mode"
                aria-pressed={coach}
                onClick={() => setCoach(!coach)}
              >
                <Compass size={18} />
                Coach
              </button>
            )}
            <button
              className="help"
              aria-label="Settings"
              title="Settings"
              onClick={() => setSettings(true)}
            >
              <Settings2 size={19} />
              <span>Settings</span>
            </button>
            <button
              className="help"
              title="How to play"
              aria-label="How to play"
              onClick={() => setHelp(true)}
            >
              <BookOpen size={19} />
              <span>How to play</span>
            </button>
            {replay || puzzles ? (
              <button className="glass" onClick={exit}>
                <LogOut size={17} />
                Lobby
              </button>
            ) : session ? (
              <button className="glass" onClick={() => setLeave(true)}>
                <LogOut size={17} />
                Lobby
              </button>
            ) : (
              <button
                className="glass join-button"
                aria-label="Join game"
                onClick={() => setJoin(true)}
              >
                <Link2 size={18} />
                Join <span className="join-label">game</span>
              </button>
            )}
          </div>
        </header>
        {library && <Library open={open} close={() => setLibrary(false)} />}
        {puzzles ? (
          <Puzzles initialTheme={puzzles.theme} />
        ) : replay ? (
          <Replay
            {...replay}
            play={(island) => {
              exit()
              setIsland(island)
            }}
          />
        ) : session ? (
          <OpenMistakes.Provider
            value={() => {
              exit()
              setPuzzles({ theme: 'mistakes' })
            }}
          >
            <Table
              key={session.id}
              again={again}
              guide={guide}
              session={session}
              exit={exit}
              coach={coach}
              dismissCoach={() => setCoach(false)}
              open={open}
            />
          </OpenMistakes.Provider>
        ) : (
          <Lobby
            puzzles={() => {
              window.scrollTo(0, 0)
              setPuzzles({})
            }}
            enter={enter}
            guide={guide}
            delay={prefs.delay}
            island={island}
          />
        )}
        {shortcuts && (
          <Modal title="Keyboard shortcuts" close={() => setShortcuts(false)}>
            <dl className="reference">
              {[
                ['?', 'Toggle shortcuts'],
                ['Tab / Shift + Tab', 'Next or previous control'],
                ['Arrows', 'Neighbouring legal spot'],
                ['Page Up / Down', 'Cycle all legal spots'],
                ['Home / End', 'First or last spot'],
                ['Enter / Space', 'Choose or play'],
                ['Escape', 'Close or cancel a build'],
                ['Ctrl / Cmd + Z', 'Take back your last move'],
              ].map(([key, text]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{text}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-4">
              Choose a build to focus the board. Use Tab to reach trades, cards and turn controls.
              Required choices stay open until you play.
            </p>
          </Modal>
        )}
        {settings && (
          <PreferencesDialog value={prefs} change={change} close={() => setSettings(false)} />
        )}
        {profile && (
          <Profile
            close={() => setProfile(false)}
            practice={(theme) => {
              setProfile(false)
              window.scrollTo(0, 0)
              setPuzzles({ theme })
            }}
          />
        )}
        {help && (
          <Help
            lobby={!session && !puzzles}
            guide={
              replay || (session && Object.values(session.tokens)[0] === null) ? undefined : guide
            }
            close={() => setHelp(false)}
          />
        )}
        {leave && (
          <Modal title="Return to lobby?" close={() => setLeave(false)}>
            <p className="mb-4">
              Your game is kept on the host's computer. Continue it from the lobby in this browser.
            </p>
            <button className="primary" onClick={exit}>
              Return to lobby
            </button>
          </Modal>
        )}
        {join && (
          <Modal title="Join a game" close={() => setJoin(false)}>
            <form
              className="grid gap-4"
              onSubmit={async (e) => {
                e.preventDefault()
                try {
                  enter({ ...(await post('join', { code })), guest: true })
                } catch (e) {
                  setError(String(e))
                }
              }}
            >
              <label>
                Invitation code
                <input
                  className="entry"
                  required
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                />
              </label>
              {error && <p role="alert">{error}</p>}
              <button className="primary">
                Join game <ArrowRight />
              </button>
            </form>
          </Modal>
        )}
      </div>
    </Settings.Provider>
  )
}

const root = createRoot(document.getElementById('root')!)
if (location.pathname === '/bridge') {
  void import('./Bridge').then(({ Bridge }) => root.render(<Bridge />))
} else if (location.pathname === '/coach') {
  void import('./ScreenCoach').then(({ ScreenCoach }) => root.render(<ScreenCoach />))
} else if (location.pathname === '/table') {
  void import('./TableMode').then(({ TableMode }) => root.render(<TableMode />))
} else {
  root.render(<App />)
  if (import.meta.env.PROD && 'serviceWorker' in navigator) {
    navigator.serviceWorker.register('/sw.js').catch(() => {
      console.warn('Offline help is unavailable in this browser.')
    })
  }
}
