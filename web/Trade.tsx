import { useState } from 'react'
import { ArrowRight, Landmark, Plus, UsersRound } from 'lucide-react'
import { Question } from './Modal'
import { label, resources, type Frame, type Move } from './types'

type Props = { s: Frame; act: (move: Move) => void }
export const cardName = (code: number) => (code < 5 ? '1 ' : '2 ') + resources[code % 5]

function Bundle({
  title,
  value,
  choices,
  change,
}: {
  title: string
  value: number
  choices?: number[]
  change?: (code: number) => void
}) {
  return (
    <label className="trade-side">
      {title}
      <span className={'trade-card r' + (value % 5)}>
        {choices && change ? (
          <select aria-label={title} value={value} onChange={(e) => change(Number(e.target.value))}>
            {[...new Set(choices)]
              .sort((a, b) => a - b)
              .map((code) => (
                <option key={code} value={code}>
                  {cardName(code)}
                </option>
              ))}
          </select>
        ) : (
          cardName(value)
        )}
      </span>
    </label>
  )
}

export function Trade({ s, act, close }: Props & { close: () => void }) {
  const offers = s.actions.filter((m) => m.kind === 'OFFER')
  const bank = s.actions.filter((m) => m.kind === 'TRADE')
  const [players, setPlayers] = useState(offers.length > 0)
  const [offer, setOffer] = useState(offers[0])
  const wants = offers.filter((m) => m.a === offer.a)
  function give(a: number) {
    const options = offers.filter((m) => m.a === a)
    setOffer(options.find((m) => m.b === offer.b) ?? options[0])
  }
  return (
    <Question
      title="Trade"
      close={close}
      note={
        players && (
          <span aria-live="polite">
            {s.offers_left} {s.offers_left === 1 ? 'offer' : 'offers'} left
          </span>
        )
      }
    >
      <div className="tabs" role="group" aria-label="Trade with">
        <button aria-pressed={players} disabled={!offers.length} onClick={() => setPlayers(true)}>
          <UsersRound /> Players
        </button>
        <button aria-pressed={!players} disabled={!bank.length} onClick={() => setPlayers(false)}>
          <Landmark /> Bank
        </button>
      </div>
      {players ? (
        <>
          <div className="trade-pair">
            <Bundle
              title="You give"
              value={offer.a}
              choices={offers.map((m) => m.a)}
              change={give}
            />
            <ArrowRight aria-hidden />
            <Bundle
              title="You get"
              value={offer.b}
              choices={wants.map((m) => m.b)}
              change={(b) => setOffer(wants.find((m) => m.b === b)!)}
            />
          </div>
          <button className="primary" onClick={() => act(offer)}>
            Send offer
          </button>
        </>
      ) : (
        <div className="question-actions">
          {bank.map((m) => (
            <button className="secondary" key={m.id} onClick={() => act(m)}>
              {m.label}
            </button>
          ))}
        </div>
      )}
    </Question>
  )
}

/** Year of Plenty: two cards from the bank, as far as it has them. */
export function Plenty({
  moves,
  act,
  close,
}: {
  moves: Move[]
  act: Props['act']
  close: () => void
}) {
  const [first, setFirst] = useState(moves[0].a)
  const [second, setSecond] = useState(moves[0].b)
  const pair = (a: number, b: number) =>
    moves.find((m) => (m.a === a && m.b === b) || (m.a === b && m.b === a))
  const partners = (a: number) => resources.flatMap((_, b) => (pair(a, b) ? [b] : []))
  return (
    <Question title="Year of Plenty" close={close}>
      <div className="trade-pair">
        <Bundle
          title="First card"
          value={first}
          choices={resources.flatMap((_, a) => (partners(a).length ? [a] : []))}
          change={(a) => {
            setFirst(a)
            if (!pair(a, second)) setSecond(partners(a)[0])
          }}
        />
        <Plus aria-hidden />
        <Bundle title="Second card" value={second} choices={partners(first)} change={setSecond} />
      </div>
      <button className="primary" onClick={() => act(pair(first, second)!)}>
        Take cards
      </button>
    </Question>
  )
}

export function TradeReply({ s, act, offer }: Props & { offer: Move }) {
  const owner = s.turn_player === s.player
  const give = owner ? offer.a : offer.b
  const get = owner ? offer.b : offer.a
  const accept = s.actions.find((m) => m.kind === 'ACCEPT')
  const cancel = s.actions.find((m) => m.kind === (owner ? 'CANCEL' : 'DECLINE'))!
  return (
    <Question
      title={owner ? 'Choose a partner' : 'Offer from ' + label(s, s.turn_player)}
      note={
        !owner &&
        `You ${accept ? '' : 'only '}have ${s.resources[give % 5]} ${resources[give % 5]} and ${s.resources[get % 5]} ${resources[get % 5]}.`
      }
    >
      <div className="trade-pair">
        <Bundle title="You give" value={give} />
        <ArrowRight aria-hidden />
        <Bundle title="You get" value={get} />
      </div>
      <div className="question-actions">
        <button className="secondary" onClick={() => act(cancel)}>
          {cancel.label}
        </button>
        {accept && (
          <button className="primary" onClick={() => act(accept)}>
            Accept
          </button>
        )}
        {s.actions
          .filter((m) => m.kind === 'CONFIRM')
          .map((m) => (
            <button className="primary" key={m.id} onClick={() => act(m)}>
              Trade with {label(s, m.a)} · {s.visible_vp[m.a]} VP
            </button>
          ))}
      </div>
    </Question>
  )
}
