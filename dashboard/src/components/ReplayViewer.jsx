// dashboard/src/components/ReplayViewer.jsx

import { useState, useEffect } from "react"

const API = "http://localhost:8000"

export default function ReplayViewer() {
  const [logs, setLogs] = useState([])
  const [selected, setSelected] = useState(null)
  const [events, setEvents] = useState([])
  const [playing, setPlaying] = useState(false)
  const [currentStep, setCurrentStep] = useState(0)

  useEffect(() => {
    fetch(`${API}/logs`)
      .then(r => r.json())
      .then(data => setLogs(data.logs))
  }, [])

  function loadReplay(log) {
    setSelected(log)
    setPlaying(false)
    setCurrentStep(0)
    fetch(`${API}/logs/${log.task}/${log.episode_id}`)
      .then(r => r.json())
      .then(data => setEvents(data.events))
  }

  // Animate through steps one by one
  useEffect(() => {
    if (!playing) return
    const stepEvents = events.filter(e => e.event === "step")
    if (currentStep >= stepEvents.length) {
      setPlaying(false)
      return
    }
    const timer = setTimeout(() => {
      setCurrentStep(s => s + 1)
    }, 800)
    return () => clearTimeout(timer)
  }, [playing, currentStep, events])

  const stepEvents = events.filter(e => e.event === "step")
  const startEvent = events.find(e => e.event === "episode_start")
  const endEvent = events.find(e => e.event === "episode_end")
  const visibleSteps = stepEvents.slice(0, playing ? currentStep : stepEvents.length)

  return (
    <div style={styles.container}>
      <h2 style={styles.title}>📼 Trajectory Replay</h2>

      {/* Log selector */}
      <div style={styles.logList}>
        {logs.length === 0 && (
          <div style={styles.empty}>No episodes logged yet. Run a task first.</div>
        )}
        {logs.map((log, i) => (
          <div
            key={i}
            onClick={() => loadReplay(log)}
            style={selected?.episode_id === log.episode_id ? styles.logItemActive : styles.logItem}
          >
            <span style={styles.logTask}>{log.task}</span>
            <span style={styles.logId}>{log.episode_id}</span>
          </div>
        ))}
      </div>

      {/* Replay viewer */}
      {selected && events.length > 0 && (
        <div style={styles.viewer}>
          <div style={styles.replayHeader}>
            <div>
              <div style={styles.replayTask}>{startEvent?.task_name}</div>
              <div style={styles.replayDesc}>{startEvent?.task_description}</div>
            </div>
            <div style={styles.replayControls}>
              <button
                onClick={() => { setCurrentStep(0); setPlaying(true) }}
                style={styles.btn}
                disabled={playing}
              >
                ▶ Play
              </button>
              <button
                onClick={() => setPlaying(false)}
                style={styles.btn}
                disabled={!playing}
              >
                ⏸ Pause
              </button>
              <button
                onClick={() => { setCurrentStep(0); setPlaying(false) }}
                style={styles.btn}
              >
                ↺ Reset
              </button>
            </div>
          </div>

          {/* Steps */}
          <div style={styles.steps}>
            {visibleSteps.map((step, i) => (
              <div key={i} style={styles.step}>
                <div style={styles.stepHeader}>
                  <span style={styles.stepNum}>Step {step.step}</span>
                  <span style={step.reward > 0 ? styles.rewardPos : styles.rewardNeg}>
                    {step.reward > 0 ? "+" : ""}{step.reward}
                  </span>
                  {step.terminated && <span style={styles.solved}>✅ solved</span>}
                </div>
                <div style={styles.action}>$ {step.action}</div>
                {step.observation && step.observation !== "(no output)$" && (
                  <div style={styles.obs}>{step.observation.replace("$", "").trim()}</div>
                )}
              </div>
            ))}
          </div>

          {/* Result */}
          {endEvent && !playing && currentStep === 0 && (
            <div style={endEvent.success ? styles.resultSuccess : styles.resultFail}>
              {endEvent.success ? "✅ Solved" : "❌ Failed"} — {endEvent.total_steps} steps — reward: {endEvent.total_reward}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

const styles = {
  container: { marginTop: 32 },
  title: { fontSize: 14, color: "#8b949e", marginBottom: 12 },
  logList: {
    display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 16,
  },
  empty: { color: "#8b949e", fontSize: 13 },
  logItem: {
    background: "#161b22", border: "1px solid #30363d",
    borderRadius: 6, padding: "6px 12px", cursor: "pointer",
    display: "flex", gap: 8, alignItems: "center",
  },
  logItemActive: {
    background: "#1f6feb33", border: "1px solid #58a6ff",
    borderRadius: 6, padding: "6px 12px", cursor: "pointer",
    display: "flex", gap: 8, alignItems: "center",
  },
  logTask: { color: "#3fb950", fontSize: 12 },
  logId: { color: "#8b949e", fontSize: 11 },
  viewer: {
    background: "#161b22", border: "1px solid #30363d",
    borderRadius: 6, padding: 16,
  },
  replayHeader: {
    display: "flex", justifyContent: "space-between",
    alignItems: "flex-start", marginBottom: 16,
  },
  replayTask: { color: "#58a6ff", fontSize: 14, fontWeight: 600 },
  replayDesc: { color: "#8b949e", fontSize: 12, marginTop: 4, maxWidth: 500 },
  replayControls: { display: "flex", gap: 8 },
  btn: {
    background: "#21262d", color: "#e6edf3",
    border: "1px solid #30363d", padding: "6px 14px",
    borderRadius: 6, cursor: "pointer", fontSize: 12,
  },
  steps: {
    display: "flex", flexDirection: "column", gap: 8,
    maxHeight: 400, overflowY: "auto",
  },
  step: {
    background: "#0d1117", border: "1px solid #21262d",
    borderRadius: 6, padding: "8px 12px",
  },
  stepHeader: { display: "flex", gap: 8, alignItems: "center", marginBottom: 4 },
  stepNum: { color: "#8b949e", fontSize: 11 },
  rewardPos: {
    fontSize: 11, background: "#0d2818",
    color: "#3fb950", padding: "1px 6px", borderRadius: 4,
  },
  rewardNeg: {
    fontSize: 11, background: "#2d1117",
    color: "#f85149", padding: "1px 6px", borderRadius: 4,
  },
  solved: { fontSize: 11, color: "#3fb950" },
  action: { color: "#79c0ff", fontSize: 13, marginBottom: 4 },
  obs: { color: "#8b949e", fontSize: 12, whiteSpace: "pre-wrap" },
  resultSuccess: {
    marginTop: 12, background: "#0d2818", border: "1px solid #3fb950",
    padding: "8px 12px", borderRadius: 6, fontSize: 13, color: "#3fb950",
  },
  resultFail: {
    marginTop: 12, background: "#2d1117", border: "1px solid #f85149",
    padding: "8px 12px", borderRadius: 6, fontSize: 13, color: "#f85149",
  },
}