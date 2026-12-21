export default function ErrorPanel({ title, message, actionLabel, onAction }) {
  return (
    <div className="card error-panel" role="alert">
      <h2>{title}</h2>
      <p>{message}</p>
      {onAction && (
        <button type="button" className="primary" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  )
}
