// dashboard/src/components/TaskSelector.jsx

export default function TaskSelector({ tasks, selected, onChange, disabled }) {
    return (
      <select
        value={selected || ""}
        onChange={e => onChange(e.target.value)}
        disabled={disabled}
        style={{
          background: "#161b22",
          color: "#e6edf3",
          border: "1px solid #30363d",
          padding: "10px 16px",
          borderRadius: 6,
          fontSize: 14,
          cursor: disabled ? "not-allowed" : "pointer",
          minWidth: 200,
        }}
      >
        {tasks.map(t => (
          <option key={t.name} value={t.name}>
            [{t.difficulty}] {t.name}
          </option>
        ))}
      </select>
    )
  }