import { useState } from 'react'
import { ArrowLeft, ArrowRight, GraduationCap } from 'lucide-react'
import type { Frame } from './types'

const steps = [
  [
    'settle',
    'Choose a corner',
    'Pick a marked corner beside several numbers. More dots mean better odds of collecting resources. Leave an empty corner between buildings.',
  ],
  [
    'road',
    'Connect a road',
    'Choose a highlighted edge to extend from your settlement. Place twice, in reverse order the second time. Your second site pays starting cards.',
  ],
  [
    'roll',
    'Roll for resources',
    'After setup, roll the dice. Matching numbers pay every adjacent settlement one resource and each city two, even on someone else’s turn.',
  ],
  [
    'build',
    'Spend your cards',
    'Compare your hand with Build costs. Select an available build, then a site. Roads open new corners and a city replaces a settlement.',
  ],
  [
    'robber',
    'Watch for seven',
    'With more than seven resources, discard half rounded down. The roller moves the robber to block a tile and steals a random card from a neighbor if possible.',
  ],
  [
    'dev',
    'Buy a development card',
    'Spend sheep, wheat and ore for a hidden card. Play one action card per turn starting next turn. Knights move the robber. Point cards count right away.',
  ],
  [
    'trade',
    'Make an exchange',
    'After rolling, use Trade to swap four matching cards for one at the bank. Harbors improve the rate. With player trading on, you can offer a deal instead.',
  ],
  [
    'win',
    'Reach 10 points',
    'Win on your turn with 10 VP. Each settlement scores one, a city two. Longest road and largest army are worth two each. Check your total beside My hand.',
  ],
]
type Progress = { step: number; active: boolean }
export function useTutorial() {
  const [progress, set] = useState<Progress>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('tidehold:guide') || 'null')
      if (saved && Number.isInteger(saved.step) && steps[saved.step])
        return { step: saved.step, active: saved.active === true }
    } catch {}
    return { step: 0, active: false }
  })
  function show(step: number, active = true) {
    const next = { step, active }
    set(next)
    localStorage.setItem('tidehold:guide', JSON.stringify(next))
  }
  return { ...progress, show, target: progress.active ? steps[progress.step][0] : undefined }
}
export type Guide = ReturnType<typeof useTutorial>

export function Tutorial({ guide, s }: { guide: Guide; s: Frame }) {
  const { step, show } = guide
  const [, title, body] = steps[step]
  const example = step === 1 && s.phase !== 'SETUP_ROAD'
  const last = step === steps.length - 1
  return (
    <section className="lesson" aria-label="First game tutorial">
      <div aria-live="polite" aria-atomic="true">
        <h3>
          <GraduationCap />
          {title}
        </h3>
        <p>
          {example
            ? 'Look for the gold line along a tile edge. Roads connect corners. After placing a settlement in setup, choose an edge next to it.'
            : step === 0 && s.phase !== 'SETUP_SETTLEMENT'
              ? 'Settlements sit on corners, like the one circled in gold. Leave an empty corner between buildings. Each adjacent tile can produce for you.'
              : body}
        </p>
      </div>
      <div className="lesson-nav">
        <button onClick={() => show(step, false)}>Skip tutorial</button>
        <span>
          {step + 1} / {steps.length}
        </span>
        <button disabled={!step} aria-label="Previous step" onClick={() => show(step - 1)}>
          <ArrowLeft size={16} />
        </button>
        <button onClick={() => (last ? show(0, false) : show(step + 1))}>
          {last ? 'Finish' : 'Next'}
          <ArrowRight size={16} />
        </button>
      </div>
    </section>
  )
}
