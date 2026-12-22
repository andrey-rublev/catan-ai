import { useRef, useState, type PointerEvent, type MouseEvent } from 'react'
import type { XY } from './types'

const fit = { scale: 1, x: 0, y: 0 }
const clamp = (value: number, max: number) => Math.max(-max, Math.min(max, value))

// Pan is measured in unscaled SVG units. Keep the point under the midpoint
// of the two fingers stationary as the distance between them changes.
export function useBoardZoom() {
  const [view, setView] = useState(fit)
  const pointers = useRef(new Map<number, XY>()).current
  const dragged = useRef(false)
  function metrics() {
    const [[x, y], [u, v] = [x, y]] = pointers.values()
    return { x: (x + u) / 2, y: (y + v) / 2, span: Math.hypot(x - u, y - v) }
  }
  function release(e: PointerEvent) {
    pointers.delete(e.pointerId)
  }
  return {
    reset: () => setView(fit),
    zoomed: view.scale > 1,
    handlers: {
      viewBox: [
        view.x - 360 / view.scale,
        view.y - 313 / view.scale,
        720 / view.scale,
        626 / view.scale,
      ].join(' '),
      onPointerDown(e: PointerEvent<SVGSVGElement>) {
        if (!pointers.size) dragged.current = false
        if (pointers.size >= 2 || e.button !== 0) return
        pointers.set(e.pointerId, [e.clientX, e.clientY])
        if (pointers.size > 1) dragged.current = true
        // Capture on the original element so a tap still activates its spot.
        ;(e.target as Element).setPointerCapture(e.pointerId)
      },
      onPointerMove(e: PointerEvent<SVGSVGElement>) {
        const start = pointers.get(e.pointerId)
        if (!start) return
        if (!dragged.current && Math.hypot(start[0] - e.clientX, start[1] - e.clientY) < 6) return
        dragged.current = true
        const from = metrics()
        pointers.set(e.pointerId, [e.clientX, e.clientY])
        const to = metrics()
        const box = e.currentTarget.getBoundingClientRect()
        const unit = Math.max(720 / box.width, 626 / box.height)
        setView((old) => {
          const scale = Math.max(1, Math.min(4, old.scale * (from.span ? to.span / from.span : 1)))
          const axis = (key: 'x' | 'y', center: number, half: number) =>
            clamp(
              old[key] + unit * ((from[key] - center) / old.scale - (to[key] - center) / scale),
              half * (1 - 1 / scale),
            )
          return {
            scale,
            x: axis('x', box.left + box.width / 2, 360),
            y: axis('y', box.top + box.height / 2, 313),
          }
        })
      },
      onPointerUp: release,
      onPointerCancel: release,
      onLostPointerCapture: release,
      onClickCapture(e: MouseEvent) {
        if (dragged.current && e.detail) e.stopPropagation()
      },
    },
  }
}
