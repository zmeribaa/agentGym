// dashboard/src/components/RewardChart.jsx

import {
    LineChart, Line, XAxis, YAxis, CartesianGrid,
    Tooltip, ReferenceLine, ResponsiveContainer
  } from "recharts"
  
  export default function RewardChart({ data }) {
    if (data.length === 0) {
      return (
        <div style={styles.empty}>
          Reward curve will appear here during the run.
        </div>
      )
    }
  
    return (
      <div style={styles.wrapper}>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
            <XAxis
              dataKey="step"
              stroke="#8b949e"
              tick={{ fontSize: 11, fill: "#8b949e" }}
              label={{ value: "step", position: "insideBottom", offset: -2, fill: "#8b949e", fontSize: 11 }}
            />
            <YAxis
              stroke="#8b949e"
              tick={{ fontSize: 11, fill: "#8b949e" }}
            />
            <Tooltip
              contentStyle={{ background: "#161b22", border: "1px solid #30363d", borderRadius: 6 }}
              labelStyle={{ color: "#8b949e" }}
              itemStyle={{ color: "#58a6ff" }}
            />
            <ReferenceLine y={0} stroke="#30363d" />
            <Line
              type="monotone"
              dataKey="total"
              name="Total Reward"
              stroke="#58a6ff"
              strokeWidth={2}
              dot={{ fill: "#58a6ff", r: 4 }}
              activeDot={{ r: 6 }}
            />
            <Line
              type="monotone"
              dataKey="reward"
              name="Step Reward"
              stroke="#3fb950"
              strokeWidth={1.5}
              strokeDasharray="4 2"
              dot={false}
            />
          </LineChart>
        </ResponsiveContainer>
        <div style={styles.legend}>
          <span style={styles.legendBlue}>— total reward</span>
          <span style={styles.legendGreen}>- - step reward</span>
        </div>
      </div>
    )
  }
  
  const styles = {
    wrapper: {
      background: "#161b22",
      border: "1px solid #30363d",
      borderRadius: 6,
      padding: 16,
      overflow: "hidden",   // contain the chart SVG so it can't expand the page
    },
    empty: {
      background: "#161b22",
      border: "1px solid #30363d",
      borderRadius: 6,
      padding: 24,
      color: "#8b949e",
      fontSize: 13,
      textAlign: "center",
      height: 200,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
    },
    legend: { display: "flex", gap: 16, marginTop: 8, justifyContent: "center" },
    legendBlue: { fontSize: 11, color: "#58a6ff" },
    legendGreen: { fontSize: 11, color: "#3fb950" },
  }