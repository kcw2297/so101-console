import { useState } from "react";
import { navigate, useConsole } from "../App";
import { ago, api, type Dataset, type Job, type JobStatus, type Metric, useFetch } from "../api";
import { LossChart } from "../LossChart";

const STATUS: Record<JobStatus, string> = { queued: "대기 중", training: "학습 중", completed: "완료", stopped: "중단", failed: "실패" };
const TONE: Record<JobStatus, string> = { queued: "", training: "UNCERTAIN", completed: "GOOD", stopped: "", failed: "BAD" };
const GRADES = { GOOD: "좋음", UNCERTAIN: "애매함", BAD: "나쁨", NONE: "미검수" };

export function Training() {
  const { run } = useConsole();
  const { data: jobs, error, reload } = useFetch<Job[]>("/training", 1500);
  const [picked, setPicked] = useState<number | null>(null);
  const job = jobs?.find((j) => j.id === picked) ?? jobs?.[0] ?? null;

  return (
    <div className="grid train">
      <div className="stack">
        <NewJob onCreated={(id) => { setPicked(id); reload(); }} />
        <section className="card">
          <h2>학습 목록</h2>
          <p className="muted">한 번에 하나씩, 추가한 순서대로 학습해요.</p>
          {error && <p role="alert">{error}</p>}
          {jobs?.length === 0 && <p className="muted">아직 학습이 없어요.</p>}
          <ul className="pick">
            {jobs?.map((j) => (
              <li key={j.id}>
                <button aria-pressed={j.id === job?.id} onClick={() => setPicked(j.id)}>
                  <span>{j.name} <em className={TONE[j.status]}>{STATUS[j.status]}</em></span>
                  <small>{j.dataset} · {j.steps.toLocaleString()} step · {ago(j.created_at)}</small>
                </button>
              </li>
            ))}
          </ul>
        </section>
      </div>
      {job && (
        <JobDetail key={job.id} job={job} onStop={() => {
          if (window.confirm("이 학습을 중단할까요? 저장된 체크포인트는 남아요.")) run(() => api(`/training/${job.id}/stop`, "POST")).then(reload);
        }} />
      )}
    </div>
  );
}

function NewJob({ onCreated }: { onCreated: (id: number) => void }) {
  const { run } = useConsole();
  const { data: datasets } = useFetch<Dataset[]>("/datasets");
  const [form, setForm] = useState({ name: "", dataset: 0, steps: 3000, batch: 64, lr: 0.001, save: 1000 });
  const [grades, setGrades] = useState<string[]>(["GOOD"]);
  const [busy, setBusy] = useState(false);
  const datasetId = form.dataset || datasets?.[0]?.id || 0;
  const number = (key: "steps" | "batch" | "lr" | "save", label: string, min: number, max: number, step: number | "any" = 1) => (
    <label>{label}
      <input type="number" required min={min} max={max} step={step} value={form[key] || ""} onChange={(e) => setForm({ ...form, [key]: Number(e.target.value) })} />
    </label>
  );
  return (
    <section className="card">
      <h2>새 학습</h2>
      {datasets?.length === 0 ? (
        <p>학습할 데이터가 없어요. <button onClick={() => navigate("/record")}>기록하러 가기</button></p>
      ) : (
        <form onSubmit={async (e) => {
          e.preventDefault();
          setBusy(true);
          let id = 0;
          const ok = await run(async () => {
            id = (await api<Job>("/training", "POST", {
              name: form.name.trim(), dataset_id: datasetId, grades, steps: form.steps, batch_size: form.batch, learning_rate: form.lr, save_every: form.save,
            })).id;
          });
          setBusy(false);
          if (ok) { setForm({ ...form, name: "" }); onCreated(id); }
        }}>
          <label>이름<input required maxLength={80} placeholder="집기 연습 1" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label>데이터셋
            <select value={datasetId} onChange={(e) => setForm({ ...form, dataset: Number(e.target.value) })}>
              {datasets?.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.episodes}개)</option>)}
            </select>
          </label>
          <fieldset>
            <legend>학습에 쓸 검수 등급</legend>
            {Object.entries(GRADES).map(([g, label]) => (
              <label key={g} className="check">
                <input type="checkbox" checked={grades.includes(g)} onChange={(e) => setGrades(e.target.checked ? [...grades, g] : grades.filter((x) => x !== g))} />{label}
              </label>
            ))}
          </fieldset>
          <details>
            <summary>학습 설정</summary>
            <div className="fields">
              {number("steps", "학습 step", 100, 20000)}
              {number("save", "저장 간격 (step)", 100, 20000)}
              {number("batch", "배치 크기", 8, 512)}
              {number("lr", "학습률", 0.00001, 0.1, "any")}
            </div>
          </details>
          <button className="primary" disabled={busy || !form.name.trim() || !grades.length || !datasetId}>학습 추가</button>
        </form>
      )}
    </section>
  );
}

function JobDetail({ job, onStop }: { job: Job; onStop: () => void }) {
  const active = job.status === "training" || job.status === "queued";
  // 끝난 직후의 마지막 값까지 받도록 상태가 바뀌면 주소를 바꿔 다시 읽는다.
  const { data: metrics } = useFetch<Metric[]>(`/training/${job.id}/metrics?s=${active ? 0 : 1}`, active ? 1000 : undefined);
  const step = metrics?.at(-1)?.step ?? 0;
  return (
    <div className="stack">
      <section className="card">
        <div className="row between">
          <h2>{job.name} <em className={TONE[job.status]}>{STATUS[job.status]}</em></h2>
          {active && <button onClick={onStop}>학습 중단</button>}
        </div>
        {job.error && <p role="alert" className="BAD">{job.error}</p>}
        <div className="meter">
          <span>진행</span><span className="num">{step.toLocaleString()} / {job.steps.toLocaleString()} step</span>
          <progress aria-label="학습 진행" value={step} max={job.steps} />
        </div>
        <LossChart metrics={metrics ?? []} steps={job.steps} />
      </section>
      <section className="card">
        <h2>체크포인트</h2>
        {job.checkpoints.length === 0 && <p className="muted">{job.save_every.toLocaleString()} step마다 저장돼요.</p>}
        <ul className="list">
          {[...job.checkpoints].reverse().map((s) => (
            <li key={s}>
              <span>{s.toLocaleString()} step</span>
              <button onClick={() => { sessionStorage.setItem("checkpoint", `${job.id}:${s}`); navigate("/inference"); }}>추론에서 쓰기</button>
            </li>
          ))}
        </ul>
      </section>
      <section className="card">
        <h2>설정</h2>
        <dl className="checks">
          {[["데이터셋", `${job.dataset} · 에피소드 ${job.episodes}개`], ["검수 등급", job.grades.map((g) => GRADES[g as keyof typeof GRADES]).join(", ")],
            ["배치 크기", job.batch_size], ["학습률", job.learning_rate], ["저장 간격", `${job.save_every.toLocaleString()} step`]].map(([k, v]) => (
            <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
          ))}
        </dl>
        <p className="muted">관절 상태만 보는 작은 신경망이에요. 최근 자세를 보고 다음 1초의 동작을 한 번에 예측해요.</p>
      </section>
    </div>
  );
}
