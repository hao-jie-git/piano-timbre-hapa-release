export function HeroPianoMotion() {
  return (
    <div className="hero-motion" aria-hidden="true">
      <div className="staff-line line-a" />
      <div className="staff-line line-b" />
      <div className="piano-keys">
        {Array.from({ length: 12 }).map((_, index) => (
          <span key={index} className={index % 3 === 1 ? 'black-key' : ''} />
        ))}
      </div>
    </div>
  )
}
