import { ChevronRight, Dices, Route, Shield } from 'lucide-react'
import { colors, names, resources } from './types'
import type { Archive } from './History'

const categories = {
  settlements: 'Settlements',
  cities: 'Cities',
  cards: 'VP cards',
  longest_road: 'Longest road',
  largest_army: 'Largest army',
}
export type Recap = {
  vp: Record<keyof typeof categories, number>[]
  rolls: number[]
  earned: number[][]
  awards: { move: number; title: 'longest_road' | 'largest_army'; holder: number | null }[]
}

function DiceChart({ rolls }: { rolls: number[] }) {
  const total = rolls.reduce((a, b) => a + b, 0)
  const expected = rolls.map((_, i) => (total * (6 - Math.abs(i - 5))) / 36)
  const max = Math.max(1, ...rolls, ...expected)
  return (
    <section className="histogram">
      <h3>
        <Dices /> {total} rolls <small>Expected with two dice</small>
      </h3>
      <ol aria-label="Roll counts and expected distribution">
        {rolls.map((count, i) => {
          const summary = `${i + 2} rolled ${count} times, expected ${expected[i].toFixed(1)}`
          return (
            <li key={i} title={summary}>
              <span className="sr-only">{summary}</span>
              <div aria-hidden="true">
                <b style={{ height: (100 * count) / max + '%' }} />
                <span
                  style={{ bottom: `calc(${(100 * Math.max(count, expected[i])) / max}% + 2px)` }}
                >
                  {count}
                </span>
                <i style={{ bottom: (100 * expected[i]) / max + '%' }} />
              </div>
              <strong aria-hidden="true">{i + 2}</strong>
            </li>
          )
        })}
      </ol>
    </section>
  )
}

export function Scorebook({ game }: { game: Archive }) {
  const { vp, rolls, earned } = game.recap!
  const order = game.scores.map((_, p) => p).sort((a, b) => game.scores[b] - game.scores[a])
  return (
    <div className="scorebook">
      <table aria-label="Final victory points and resources earned from rolls">
        <thead>
          <tr>
            <th scope="col">Final scores</th>
            {order.map((p) => (
              <th key={p} scope="col">
                <i className="dot" style={{ background: colors[game.colors[p]] }} />
                {names[game.colors[p]]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr className="vp-total">
            <th scope="row">Victory points</th>
            {order.map((p) => (
              <td key={p}>{game.scores[p]}</td>
            ))}
          </tr>
          {Object.entries(categories).map(([key, title]) => (
            <tr key={key}>
              <th scope="row">{title}</th>
              {order.map((p) => (
                <td key={p}>{vp[p][key as keyof typeof categories] || '–'}</td>
              ))}
            </tr>
          ))}
          <tr className="earned-total">
            <th scope="row">From rolls</th>
            {order.map((p) => (
              <td key={p}>{earned[p].reduce((a, b) => a + b, 0)}</td>
            ))}
          </tr>
          {resources.map((name, r) => (
            <tr key={r}>
              <th scope="row">
                <i className={'r' + r} />
                {name}
              </th>
              {order.map((p) => (
                <td key={p}>{earned[p][r] || '–'}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <DiceChart rolls={rolls} />
    </div>
  )
}

export function Awards({ game, jump }: { game: Archive; jump: (i: number) => void }) {
  const { awards } = game.recap!
  return (
    <section className="awards">
      <h3>Awards</h3>
      {!awards.length && <small>No player claimed longest road or largest army.</small>}
      {awards.map(({ move, title, holder }) => (
        <button key={move + title} className="moment" onClick={() => jump(move)}>
          {title === 'longest_road' ? <Route size={16} /> : <Shield size={16} />}
          Turn {game.steps[move - 1].turn} · {categories[title]}
          <b>{holder === null ? 'Unclaimed' : names[game.colors[holder]]}</b>
          <ChevronRight size={15} />
        </button>
      ))}
    </section>
  )
}
