import { TreePine, BrickWall, Wheat, Mountain } from 'lucide-react'

export function ResourceIcon({ id, size = 14 }: { id: number; size?: number }) {
  const Icon = [TreePine, BrickWall, null, Wheat, Mountain][id]
  return Icon ? (
    <Icon size={size} strokeWidth={2.5} />
  ) : (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
    >
      <path d="M4 11v3m6-3v3M3 11Q0 8 3 6q0-4 4-3 3-2 5 2l2 1v3h-3q0 3-8 2Z" />
    </svg>
  )
}
