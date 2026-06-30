// dashboard/src/components/MetricsPanel.jsx
//
// Reads the aggregated metrics endpoint (the "read side" of observability) and
// shows success rate / mean reward / episode count across all logged runs.

import { useEffect, useState } from "react"

const API = "http://localhost:8000"

export default function MetricsPanel({ refresh }) {
  const [metrics, setMetrics] = useState(null)

  useEffect(() => {
    fetch(`${API}/metrics`)
      .then(r => r.json())
      .then(setMetrics)
      .catch(() => {})
  }, [refresh])

  if (!metrics) return null
  const o = metrics.overall

  return (
    <div style={styles.wrap}>
      <h2 style={styles.title}>Run Metrics (all logged episodes)</h2>
      <div style={styles.cards}>
        <Card label="Episodes" value={o.episodes} />
        <Card label="Success rate" value={`${(o.success_rate * 100).toFixed(0)}%`} accent="#3fb950" />
        <Card label="Mean reward" value={o.mean_reward.toFixed(2)} />
        <Card label="Mean steps" value={o.mean_steps.toFixed(1)} />
      </div>
      <table style={styles.table}>
        <thead>
          <tr>
            <th style={styles.th}>task</th>
            <th style={styles.th}>episodes</th>
            <th style={styles.th}>success</th>
            <th style={styles.th}>mean reward</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(metrics.by_task).map(([task, m]) => (
            <tr key={task}>
              <td style={styles.td}>{task}</td>
              <td style={styles.td}>{m.episodes}</td>
              <td style={styles.td}>{(m.success_rate * 100).toFixed(0)}%</td>
              <td style={styles.td}>{m.mean_reward.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Card({ label, value, accent }) {
  return (
    <div style={styles.card}>
      <div style={styles.cardLabel}>{label}</div>
      <div style={{ ...styles.cardValue, color: accent || "#e6edf3" }}>{value}</div>
    </div>
  )
}

const styles = {
  wrap: { marginTop: 24 },
  title: { fontSize: 14, color: "#8b949e", marginBottom: 12 },
  cards: { display: "flex", gap: 12, marginBottom: 16, flexWrap: "wrap" },
  card: {
    background: "#161b22", border: "1px solid #30363d", borderRadius: 6,
    padding: "12px 18px", minWidth: 110,
  },
  cardLabel: { fontSize: 11, color: "#8b949e", marginBottom: 4 },
  cardValue: { fontSize: 22, fontWeight: 600 },
  table: { width: "100%", borderCollapse: "collapse", fontSize: 12 },
  th: { textAlign: "left", color: "#8b949e", padding: "6px 8px", borderBottom: "1px solid #30363d" },
  td: { padding: "6px 8px", borderBottom: "1px solid #21262d", color: "#e6edf3" },
}
