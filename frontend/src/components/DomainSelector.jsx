export default function DomainSelector({ domains, value, onChange, disabled }) {
  return (
    <div className="segmented" role="tablist" aria-label="Domain">
      {Object.values(domains).map((d) => (
        <button
          key={d.name}
          role="tab"
          aria-selected={value === d.name}
          className={value === d.name ? 'seg active' : 'seg'}
          disabled={disabled}
          onClick={() => onChange(d.name)}
        >
          {d.display_name}
        </button>
      ))}
    </div>
  )
}
