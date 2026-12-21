import { useState } from 'react'
import { ArrowRight, Landmark, UsersRound } from 'lucide-react'
import { QuickRules } from './Rules'
import { Modal } from './Modal'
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
    <Modal title="Trade" close={close}>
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
          <p className="trade-note" aria-live="polite">
            {s.offers_left} {s.offers_left === 1 ? 'offer' : 'offers'} left this turn. Everyone sees
            your offer. You choose who to trade with.
          </p>
          <button className="primary" onClick={() => act(offer)}>
            Send offer
          </button>
        </>
      ) : (
        <div className="grid gap-2 mt-4">
          {bank.map((m) => (
            <button className="secondary" key={m.id} onClick={() => act(m)}>
              {m.label}
            </button>
          ))}
        </div>
      )}
      <QuickRules />
    </Modal>
  )
}

export function TradeReply({
  s,
  act,
  offer,
  tips,
}: Props & { offer: Move; tips?: React.ReactNode }) {
  const owner = s.turn_player === s.player
  const give = owner ? offer.a : offer.b
  const get = owner ? offer.b : offer.a
  const accept = s.actions.find((m) => m.kind === 'ACCEPT')
  const cancel = s.actions.find((m) => m.kind === (owner ? 'CANCEL' : 'DECLINE'))!
  return (
    <Modal title={owner ? 'Choose a partner' : 'Offer from ' + label(s, s.turn_player)}>
      {tips}
      <div className="trade-pair">
        <Bundle title="You give" value={give} />
        <ArrowRight aria-hidden />
        <Bundle title="You get" value={get} />
      </div>
      <p className="trade-note">
        {owner
          ? 'Pick one player to complete the trade.'
          : accept
            ? `You have ${s.resources[give % 5]} ${resources[give % 5]}. The proposer chooses who to trade with.`
            : `You only have ${s.resources[give % 5]} ${resources[give % 5]} in hand.`}
      </p>
      <div className={owner ? 'grid gap-3' : 'flex gap-3'}>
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
      <QuickRules />
    </Modal>
  )
}
