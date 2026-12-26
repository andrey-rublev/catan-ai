export const topics = {
  discard: {
    title: 'Discarding on a seven',
    body: 'If you hold more than seven resources when anyone rolls a seven, discard half, rounded down. With nine cards, give up four. Pick your next build first and keep the resources that are hardest to replace.',
  },
  player_trade: {
    title: 'Trading with players',
    body: 'After rolling, offer one or two matching cards for one or two of another kind. Everyone can see the offer. Choose one player who accepts or withdraw. You can make three offers per turn. Check what the other player could build with your cards.',
  },
  end_turn: {
    title: 'Before you end your turn',
    body: 'Check for a winning build or an award first. Compare your hand with the build costs, then look for a trade or a playable development card. If you keep more than seven resources, a seven could cost you half your hand.',
  },
}

export function RuleTopic({ topic }: { topic: keyof typeof topics }) {
  const { title, body } = topics[topic]
  return (
    <p>
      <b>{title}.</b> {body}
    </p>
  )
}

export function Reference() {
  return (
    <>
      <dl className="reference">
        <div>
          <dt>Road</dt>
          <dd>Wood + brick</dd>
        </div>
        <div>
          <dt>Settlement</dt>
          <dd>Wood + brick + sheep + wheat</dd>
        </div>
        <div>
          <dt>City</dt>
          <dd>2 wheat + 3 ore</dd>
        </div>
        <div>
          <dt>Dev card</dt>
          <dd>Sheep + wheat + ore</dd>
        </div>
      </dl>
      <p>
        <b>Reach 10 victory points</b> on your turn. Settlements score 1, cities score 2 and each
        victory point card adds 1. Longest road and largest army add 2 each.
      </p>
    </>
  )
}

export function QuickRules() {
  return (
    <details className="guide mt-4">
      <summary>Build costs and victory points</summary>
      <Reference />
    </details>
  )
}
