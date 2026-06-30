// dashboard/src/App.jsx

import { useState, useEffect, useRef } from "react"
import TaskSelector from "./components/TaskSelector"
import StepFeed from "./components/StepFeed"
import RewardChart from "./components/RewardChart"
// dashboard/src/App.jsx — add these imports at the top
import ReplayViewer from "./components/ReplayViewer"
import CurriculumProgress from "./components/CurriculumProgress"
import MetricsPanel from "./components/MetricsPanel"


const API = "http://localhost:8000"

export default function App() {
  const [tasks, setTasks] = useState([])
  const [selectedTask, setSelectedTask] = useState(null)
  const [running, setRunning] = useState(false)
  const [episode, setEpisode] = useState(null)
  const [steps, setSteps] = useState([])
  const [rewardHistory, setRewardHistory] = useState([])
  const [refreshCurriculum, setRefreshCurriculum] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const eventSourceRef = useRef(null)
  const endedRef = useRef(false)  // true once the run ended cleanly (success or run_error)

  // Load available tasks on mount
  useEffect(() => {
    fetch(`${API}/tasks`)
      .then(r => r.json())
      .then(data => {
        setTasks(data.tasks)
        fetch(`${API}/curriculum/next`)
        .then(r => r.json())
        .then(rec => setSelectedTask(rec.next_task?.name || data.tasks[0]?.name))
      })
      .catch(() => setError("Cannot reach the API on :8000 — is `make api` running?"))
  }, [])

  function startRun() {
    if (!selectedTask || running) return

    // Reset state
    setSteps([])
    setRewardHistory([])
    setResult(null)
    setEpisode(null)
    setError(null)
    setRunning(true)
    endedRef.current = false
    

    // Close any existing stream
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
    }

    const es = new EventSource(`${API}/run/${selectedTask}`)
    eventSourceRef.current = es

    es.addEventListener("episode_start", e => {
      const data = JSON.parse(e.data)
      setEpisode(data)
    })

    es.addEventListener("step", e => {
      const data = JSON.parse(e.data)
      setSteps(prev => [...prev, data])
      setRewardHistory(prev => [...prev, {
        step: data.step,
        reward: data.reward,
        total: data.total_reward,
      }])
    })

    es.addEventListener("episode_end", e => {
      const data = JSON.parse(e.data)
      endedRef.current = true
      setResult(data)
      setRunning(false)
      setRefreshCurriculum(r => r + 1)
      es.close()
      fetch(`${API}/curriculum/next`)
        .then(r => r.json())
        .then(rec => setSelectedTask(rec.next_task.name))
    })

    es.addEventListener("run_error", e => {
      endedRef.current = true
      setError(JSON.parse(e.data).message)
      setRunning(false)
      es.close()
    })

    es.onerror = () => {
      // Fires on connection drop/close. Only a problem if the run didn't already
      // end cleanly (success or a run_error we already surfaced).
      if (!endedRef.current) {
        setError("Couldn't reach the API or the run dropped — is `make api` running (and the key set for terminal tasks)?")
      }
      setRunning(false)
      es.close()
    }
  }

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <h1 style={styles.title}>🏋️ AgentGym</h1>
        <p style={styles.subtitle}>LLM agent • sandboxed terminal • live reward</p>
      </div>

      <div style={styles.controls}>
        <TaskSelector
          tasks={tasks}
          selected={selectedTask}
          onChange={setSelectedTask}
          disabled={running}
        />
        <button
          onClick={startRun}
          disabled={running || !selectedTask}
          style={running ? styles.buttonRunning : styles.button}
        >
          {running ? "⏳ Running..." : "▶ Run Agent"}
        </button>
      </div>

      {episode && (
        <div style={styles.episodeBadge}>
          <span style={styles.badgeLabel}>Episode</span>
          <span style={styles.badgeId}>{episode.episode_id}</span>
          <span style={styles.badgeTask}>{episode.task_name}</span>
          {episode.env_type && <span style={styles.badgeEnv}>{episode.env_type}</span>}
          {episode.difficulty && <span style={styles.badgeLabel}>{episode.difficulty}</span>}
        </div>
      )}

      {episode && (
        <div style={styles.taskDesc}>
          {episode.task_description}
        </div>
      )}

      {error && (
        <div style={styles.resultFail}>⚠️ {error}</div>
      )}

      {result && (
        <div style={result.success ? styles.resultSuccess : styles.resultFail}>
          {result.success ? "✅ Task Solved" : "❌ Failed"} —
          {result.total_steps} steps — total reward: {result.total_reward}
        </div>
      )}

      <div style={styles.main}>
        <div style={styles.left}>
          <h2 style={styles.sectionTitle}>Agent Steps</h2>
          <StepFeed steps={steps} />
        </div>
        <div style={styles.right}>
          <h2 style={styles.sectionTitle}>Reward Curve</h2>
          <RewardChart data={rewardHistory} />
        </div>
      </div>
      <CurriculumProgress refresh={refreshCurriculum} />
      <MetricsPanel refresh={refreshCurriculum} />
      <ReplayViewer />
    </div>
  )
}

const styles = {
  container: {
    fontFamily: "'Fira Code', 'Courier New', monospace",
    background: "#0d1117",
    minHeight: "100vh",
    color: "#e6edf3",
    padding: "24px 32px",
  },
  header: { marginBottom: 24 },
  title: { fontSize: 28, margin: 0, color: "#58a6ff" },
  subtitle: { margin: "4px 0 0", color: "#8b949e", fontSize: 13 },
  controls: { display: "flex", gap: 12, alignItems: "center", marginBottom: 16 },
  button: {
    background: "#238636", color: "#fff", border: "none",
    padding: "10px 24px", borderRadius: 6, cursor: "pointer",
    fontSize: 14, fontWeight: 600,
  },
  buttonRunning: {
    background: "#1f6feb", color: "#fff", border: "none",
    padding: "10px 24px", borderRadius: 6, cursor: "not-allowed",
    fontSize: 14, fontWeight: 600,
  },
  episodeBadge: {
    display: "flex", gap: 8, alignItems: "center", marginBottom: 8,
  },
  badgeLabel: { color: "#8b949e", fontSize: 12 },
  badgeId: {
    background: "#161b22", border: "1px solid #30363d",
    padding: "2px 8px", borderRadius: 4, fontSize: 12, color: "#58a6ff",
  },
  badgeTask: {
    background: "#161b22", border: "1px solid #30363d",
    padding: "2px 8px", borderRadius: 4, fontSize: 12, color: "#3fb950",
  },
  badgeEnv: {
    background: "#161b22", border: "1px solid #30363d",
    padding: "2px 8px", borderRadius: 4, fontSize: 12, color: "#d29922",
  },
  taskDesc: {
    background: "#161b22", border: "1px solid #30363d",
    padding: "10px 16px", borderRadius: 6,
    fontSize: 13, color: "#e6edf3", marginBottom: 16,
  },
  resultSuccess: {
    background: "#0d2818", border: "1px solid #3fb950",
    padding: "10px 16px", borderRadius: 6,
    fontSize: 14, color: "#3fb950", marginBottom: 16,
  },
  resultFail: {
    background: "#2d1117", border: "1px solid #f85149",
    padding: "10px 16px", borderRadius: 6,
    fontSize: 14, color: "#f85149", marginBottom: 16,
  },
  main: { display: "flex", gap: 24, alignItems: "flex-start" },
  left: { flex: 1, minWidth: 0 },        // minWidth:0 lets the column shrink instead of
  right: { width: 380, minWidth: 0 },    // letting recharts' SVG push the layout wider
  sectionTitle: { fontSize: 14, color: "#8b949e", marginTop: 0, marginBottom: 12 },
}