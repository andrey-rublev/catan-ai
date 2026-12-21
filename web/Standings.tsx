import { Boxes, Layers, Route, ScrollText, Shield, UsersRound } from 'lucide-react'
import { colors, label, levels, names, type Frame } from './types'
import { Modal } from './Modal'

export function Players({ s }: { s: Frame }) {
  return (
    <section className="panel roster">
      <h3>
        <UsersRound />
        Players <small>10 VP to win</small>
      </h3>
      {s.seats.map((role, i) => (
        <div
          key={i}
          data-seat={i}
          aria-current={s.current_player === i && !s.scores ? 'true' : undefined}
          className={'player ' + (!s.scores && s.current_player === i ? 'active' : '')}
        >
          <div className="flex items-center gap-2">
            <span className="dot" style={{ background: colors[s.colors[i]] }} />
            <b>{label(s, i)}</b>
            <strong className="ml-auto">
              {s.scores?.[i] ?? (s.player === i ? s.my_vp : s.visible_vp[i])} VP
            </strong>
          </div>
          <div className="stats">
            <span
              role="img"
              title="Resource cards"
              aria-label={s.resource_counts[i] + ' resources'}
            >
              <Boxes />
              {s.resource_counts[i]}
            </span>
            <span
              role="img"
              title="Development cards"
              aria-label={s.dev_counts[i] + ' development cards'}
            >
              <Layers />
              {s.dev_counts[i]}
            </span>
            <span role="img" title="Road length" aria-label={'Road length ' + s.road_lengths[i]}>
              <Route />
              {s.road_lengths[i]}
            </span>
            <span role="img" title="Knights played" aria-label={s.knights[i] + ' knights'}>
              <Shield />
              {s.knights[i]}
            </span>
          </div>
          <div className="identity">
            {s.player === i && <span>{names[s.colors[i]]} · Your seat</span>}
            {role !== 'human' && (
              <span>
                {role === 'neural' && s.backends?.[i]
                  ? `Hard · ${s.backends[i] === 'torch' ? 'PyTorch' : 'Portable'} · ${s.search?.[i] ? 'Search' : 'No search'}`
                  : levels[role]}
                {role !== s.requested[i] ? ' · fallback' : ''}
              </span>
            )}
            {s.longest_road === i && <b>★ Longest road</b>}
            {s.largest_army === i && <b>★ Largest army</b>}
          </div>
        </div>
      ))}
    </section>
  )
}

export function Journal({ s }: { s: Pick<Frame, 'log' | 'rev' | 'player' | 'seats' | 'colors'> }) {
  return (
    <section className="panel journal">
      <h3>
        <ScrollText />
        Game log <small>Latest first</small>
      </h3>
      <ol tabIndex={0} aria-label="Recent moves" aria-live="polite" aria-relevant="additions">
        {!s.log.length && <li>Island ready. Setup begins.</li>}
        {s.log
          .slice()
          .reverse()
          .map(([i, text], j) => (
            <li key={s.rev - j}>
              <i className="dot" style={{ background: colors[s.colors[i]] }} />
              <span>
                <b>{label(s, i)}</b>{' '}
                {text.replace(/seat (\d+)/g, (_, seat) =>
                  Number(seat) - 1 === s.player ? 'you' : label(s, Number(seat) - 1),
                )}
              </span>
            </li>
          ))}
      </ol>
    </section>
  )
}

export function Finish({
  s,
  exit,
  close,
  children,
}: {
  children: React.ReactNode
  s: Frame
  exit: () => void
  close: () => void
}) {
  const outcome =
    s.winner === null ? 'Draw' : s.winner === s.player ? 'You won!' : label(s, s.winner) + ' wins!'
  return (
    <Modal title="Game recap" close={close}>
      <div className="recap-heading">
        <img src="/crest.svg" alt="" width="38" height="38" />
        <strong>{outcome}</strong>
        <span>Turn {s.turn}</span>
      </div>
      {children}
      <div className="flex gap-2">
        <button className="secondary grow" onClick={close}>
          View board
        </button>
        <button className="primary grow" onClick={exit}>
          Play again
        </button>
      </div>
    </Modal>
  )
}
