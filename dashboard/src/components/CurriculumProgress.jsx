// dashboard/src/components/CurriculumProgress.jsx

import { useState, useEffect } from "react"

const API = "http://localhost:8000"

export default function CurriculumProgress(props) {
  const [stats, setStats] = useState(null)

  useEffect(() => {
    fetch(`${API}/curriculum/stats`)
      .then(r => r.json())
      .then(setStats)
  }, [props.refresh])

  if (!stats) return null

  const { task_stats, unlocked_difficulties } = stats
  const difficulties = ["easy", "medium", "hard"]

  const colors = { easy: "#3fb950", medium: "#f0883e", hard: "#f85149" }

  return (
    <div style={styles.container}>
      <h2 style={styles.title}>🎓 Curriculum Progress</h2>
      <div style={styles.badges}>
        {difficulties.map(d => (
          <div
            key={d}
            style={unlocked_difficulties.includes(d) ? {...styles.badge, borderColor: colors[d]} : styles.badgeLocked}
          >
            <span style={unlocked_difficulties.includes(d) ? {color: colors[d]} : {color: "#8b949e"}}>
              {unlocked_difficulties.includes(d) ? "🔓" : "🔒"} {d}
            </span>
          </div>
        ))}
      </div>
      <div style={styles.taskGrid}>
        {Object.entries(task_stats).map(([name, s]) => (
          <div key={name} style={styles.taskStat}>
            <span style={styles.taskName}>{name}</span>
            <span style={styles.taskNumbers}>
              <span style={styles.solves}>{s.solves} solved</span>
              <span style={styles.attempts}>{s.attempts} attempts</span>
            </span>
          </div>
        ))}
        {Object.keys(task_stats).length === 0 && (
          <div style={styles.empty}>No episodes recorded yet.</div>
        )}
      </div>
    </div>
  )
}

const styles = {
  container: { marginTop: 32 },
  title: { fontSize: 14, color: "#8b949e", marginBottom: 12 },
  badges: { display: "flex", gap: 8, marginBottom: 16 },
  badge: {
    background: "#161b22", border: "1px solid",
    borderRadius: 6, padding: "4px 12px", fontSize: 12,
  },
  badgeLocked: {
    background: "#161b22", border: "1px solid #30363d",
    borderRadius: 6, padding: "4px 12px", fontSize: 12,
  },
  taskGrid: { display: "flex", flexDirection: "column", gap: 6 },
  taskStat: {
    background: "#161b22", border: "1px solid #30363d",
    borderRadius: 6, padding: "8px 12px",
    display: "flex", justifyContent: "space-between", alignItems: "center",
  },
  taskName: { color: "#e6edf3", fontSize: 13 },
  taskNumbers: { display: "flex", gap: 12 },
  solves: { color: "#3fb950", fontSize: 12 },
  attempts: { color: "#8b949e", fontSize: 12 },
  empty: { color: "#8b949e", fontSize: 13 },
}