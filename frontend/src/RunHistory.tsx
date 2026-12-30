import { ago, RUN_LABEL, type RunRecord } from "./api";

const TONE = { completed: "GOOD", stopped: "UNCERTAIN", failed: "BAD" };

export function RunHistory({ runs, empty }: { runs: RunRecord[] | null; empty: string }) {
  if (!runs?.length) return <p className="muted">{runs ? empty : "불러오는 중이에요"}</p>;
  return (
    <ul className="runs">
      {runs.map((r) => (
        <li key={r.id}>
          <div className="row between">
            <span><em className={TONE[r.status]}>{RUN_LABEL[r.status]}</em> {r.title}</span>
            <small className="num">{r.seconds.toFixed(1)}초 · {ago(r.created_at)}</small>
          </div>
          {r.message && <small>{r.message}</small>}
          {r.log.length > 0 && (
            <details>
              <summary>실행 순서 {r.log.length}단계</summary>
              <ol className="log">{r.log.map((l, i) => <li key={i}><span className="num">{l.t.toFixed(1)}초</span> {l.text}</li>)}</ol>
            </details>
          )}
        </li>
      ))}
    </ul>
  );
}
