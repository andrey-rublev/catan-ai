import { useRef, useLayoutEffect, type ReactNode } from 'react'
import { X } from 'lucide-react'

export function Announcer() {
  return <div className="sr-only announcer" aria-live="polite" aria-relevant="additions" />
}

export function Modal({
  title,
  close,
  children,
}: {
  title: string
  close?: () => void
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const d = ref.current!
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog
      aria-label={title}
      ref={ref}
      onCancel={(e) => {
        e.stopPropagation()
        e.preventDefault()
        close?.()
      }}
      className="paper"
    >
      <div className="flex items-center justify-between gap-4 mb-4">
        <h2>{title}</h2>
        {close && (
          <button className="icon" aria-label="Close" onClick={close}>
            <X />
          </button>
        )}
      </div>
      <Announcer />
      {children}
    </dialog>
  )
}
