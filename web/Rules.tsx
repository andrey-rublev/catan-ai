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
