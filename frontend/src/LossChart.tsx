import { useState } from "react";
import type { Metric } from "./api";

const W = 640, H = 240, L = 52, R = 12, T = 10, B = 26;
const fmt = (v: number) => (v >= 0.01 ? v.toFixed(3) : v.toExponential(1));

/** 손실은 처음에 크게 떨어지고 나중에는 조금씩 줄어서, 끝부분도 보이도록 로그 눈금을 쓴다. */
export function LossChart({ metrics, steps }: { metrics: Metric[]; steps: number }) {
  const [at, setAt] = useState<number | null>(null);
  if (metrics.length < 2) return <p className="muted">학습이 시작되면 손실 그래프가 나타나요.</p>;
  const hasVal = metrics.some((m) => m.val_loss !== undefined);
  const all = metrics.flatMap((m) => [m.loss, m.val_loss ?? m.loss]).map((v) => Math.log10(Math.max(v, 1e-9)));
  const lo = Math.floor(Math.min(...all) * 2) / 2, hi = Math.ceil(Math.max(...all) * 2) / 2 || lo + 1;
  const x = (step: number) => L + (step / steps) * (W - L - R);
  const y = (v: number) => T + ((hi - Math.log10(Math.max(v, 1e-9))) / (hi - lo || 1)) * (H - T - B);
  const line = (key: "loss" | "val_loss") => metrics.filter((m) => m[key] !== undefined).map((m) => `${x(m.step).toFixed(1)},${y(m[key]!).toFixed(1)}`).join(" ");
  const ticks = Array.from({ length: Math.round((hi - lo) * 2) + 1 }, (_, i) => 10 ** (lo + i / 2));
  const m = at === null ? null : metrics[Math.min(at, metrics.length - 1)];
  return (
    <div className="chart">
      <p className="legend"><span className="s1" /> 학습 손실 {hasVal && <><span className="s2" /> 검증 손실 (학습에 쓰지 않은 에피소드)</>}</p>
      <div className="plot">
        <svg
          viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0}
          aria-label={`손실 그래프. 마지막 step ${metrics.at(-1)!.step}, 학습 손실 ${fmt(metrics.at(-1)!.loss)}`}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const step = (((e.clientX - box.left) / box.width) * W - L) / (W - L - R) * steps;
            setAt(metrics.reduce((best, p, i) => (Math.abs(p.step - step) < Math.abs(metrics[best].step - step) ? i : best), 0));
          }}
          onPointerLeave={() => setAt(null)}
          onFocus={() => setAt((v) => v ?? metrics.length - 1)}
          onBlur={() => setAt(null)}
          onKeyDown={(e) => {
            const d = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
            if (d) { e.preventDefault(); setAt((v) => Math.max(0, Math.min(metrics.length - 1, (v ?? metrics.length - 1) + d))); }
          }}
        >
          {ticks.map((v) => (
            <g key={v}><line className="grid-line" x1={L} x2={W - R} y1={y(v)} y2={y(v)} /><text x={L - 8} y={y(v) + 4} textAnchor="end">{fmt(v)}</text></g>
          ))}
          {[0, 0.5, 1].map((r) => (
            <text key={r} x={x(steps * r)} y={H - 6} textAnchor={r === 0 ? "start" : r === 1 ? "end" : "middle"}>{Math.round(steps * r).toLocaleString()}{r === 1 ? " step" : ""}</text>
          ))}
          {hasVal && <polyline className="s2" points={line("val_loss")} />}
          <polyline className="s1" points={line("loss")} />
          {m && (
            <>
              <line className="cross" x1={x(m.step)} x2={x(m.step)} y1={T} y2={H - B} />
              {m.val_loss !== undefined && <circle className="s2" cx={x(m.step)} cy={y(m.val_loss)} r={4} />}
              <circle className="s1" cx={x(m.step)} cy={y(m.loss)} r={4} />
            </>
          )}
        </svg>
        {m && (
          <div className="tip" style={x(m.step) > W / 2 ? { right: `${100 - (x(m.step) / W) * 100 + 2}%` } : { left: `${(x(m.step) / W) * 100 + 2}%` }}>
            <b>{m.step.toLocaleString()} step</b>
            <span>학습 {fmt(m.loss)}</span>
            {m.val_loss !== undefined && <span>검증 {fmt(m.val_loss)}</span>}
          </div>
        )}
      </div>
      <details>
        <summary>표로 보기</summary>
        <div className="scroll">
          <table>
            <thead><tr><th>step</th><th>학습 손실</th>{hasVal && <th>검증 손실</th>}</tr></thead>
            <tbody>
              {metrics.filter((_, i) => i % 10 === 9 || i === metrics.length - 1).map((p) => (
                <tr key={p.step}><td>{p.step}</td><td>{fmt(p.loss)}</td>{hasVal && <td>{p.val_loss === undefined ? "" : fmt(p.val_loss)}</td>}</tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
