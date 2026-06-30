// dashboard/src/components/StepFeed.jsx

import { useEffect, useRef } from "react"

const fmt = (n) => (n > 0 ? "+" : "") + Number(n).toFixed(3)

export default function StepFeed({ steps }) {
  const feedRef = useRef(null)

  // Auto-scroll to the latest step WITHIN the feed only. scrollIntoView() would
  // scroll every ancestor including the window, yanking the whole page down on
  // each step; setting the container's own scrollTop keeps the page still.
  useEffect(() => {
    const el = feedRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [steps])

  if (steps.length === 0) {
    return (
      <div style={styles.empty}>
        Pick a task and hit Run to watch the agent work.
      </div>
    )
  }

  return (
    <div style={styles.feed} ref={feedRef}>
      {steps.map((step, i) => (
        <div key={i} style={styles.step}>
          <div style={styles.stepHeader}>
            <span style={styles.stepNum}>Step {step.step}</span>
            <span style={step.reward > 0 ? styles.rewardPos : styles.rewardNeg}>
              {step.reward > 0 ? "+" : ""}{step.reward}
            </span>
            {step.terminated && <span style={styles.solved}>✅ solved</span>}
            {step.truncated && <span style={styles.failed}>❌ truncated</span>}
          </div>
          <div style={styles.action}>$ {String(step.action)}</div>
          {step.observation && step.observation !== "(no output)" && (
            <div style={styles.obs}>
              {Array.isArray(step.observation)
                ? JSON.stringify(step.observation)
                : step.observation}
            </div>
          )}
          {step.reward_breakdown && (
            <div style={styles.breakdown}>
              <span>step {fmt(step.reward_breakdown.step_penalty)}</span>
              <span>shape {fmt(step.reward_breakdown.shaping)}</span>
              {step.reward_breakdown.success !== 0 && (
                <span style={{ color: "#3fb950" }}>success {fmt(step.reward_breakdown.success)}</span>
              )}
              {step.reward_breakdown.anti_hacking !== 0 && (
                <span style={{ color: "#f85149" }}>hack {fmt(step.reward_breakdown.anti_hacking)}</span>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}

const styles = {
  feed: {
    background: "#0d1117",
    border: "1px solid #30363d",
    borderRadius: 6,
    maxHeight: 520,
    overflowY: "auto",
    padding: 12,
    display: "flex",
    flexDirection: "column",
    gap: 10,
  },
  empty: {
    background: "#161b22",
    border: "1px solid #30363d",
    borderRadius: 6,
    padding: 24,
    color: "#8b949e",
    fontSize: 13,
    textAlign: "center",
  },
  step: {
    background: "#161b22",
    border: "1px solid #30363d",
    borderRadius: 6,
    padding: "10px 12px",
  },
  stepHeader: {
    display: "flex", gap: 8, alignItems: "center", marginBottom: 6,
  },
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
  failed: { fontSize: 11, color: "#f85149" },
  action: { color: "#79c0ff", fontSize: 13, marginBottom: 4 },
  obs: { color: "#8b949e", fontSize: 12, whiteSpace: "pre-wrap" },
  breakdown: {
    display: "flex", gap: 10, marginTop: 6, fontSize: 10,
    color: "#6e7681", flexWrap: "wrap",
  },
}