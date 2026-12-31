import { Pause, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useConsole } from "../App";
import { api, clock, type Dataset, type Episode, type Frames, type Grade, type Pose, useFetch } from "../api";
import { EpisodeCameras } from "../Cameras";
import { RobotView } from "../RobotView";

const GRADES: Grade[] = ["GOOD", "UNCERTAIN", "BAD"];
const GRADE_LABEL = { GOOD: "좋음", UNCERTAIN: "애매함", BAD: "나쁨" };
type Filter = Grade | "ALL" | "NONE";

export function Datasets() {
  const { data: datasets, error, reload: reloadDatasets } = useFetch<Dataset[]>("/datasets");
  const [picked, setPicked] = useState<number | null>(null);
  const dataset = datasets?.find((d) => d.id === picked) ?? datasets?.[0] ?? null;
  const { data: episodes, reload } = useFetch<Episode[]>(dataset ? `/datasets/${dataset.id}/episodes` : null);
  const [filter, setFilter] = useState<Filter>("ALL");
  const [episodeId, setEpisodeId] = useState<number | null>(null);
  const shown = episodes?.filter((e) => filter === "ALL" || (filter === "NONE" ? !e.grade : e.grade === filter));
  // 검수하면 필터에서 빠질 수 있으므로, 고른 에피소드는 전체 목록에서 찾는다.
  const episode = episodes?.find((e) => e.id === episodeId) ?? shown?.[0] ?? null;

  if (error) return <p role="alert">{error}</p>;
  if (!datasets) return <p className="muted">불러오는 중이에요</p>;
  if (!dataset) return <div className="card empty"><h2>아직 데이터셋이 없어요</h2><p className="muted">기록 메뉴에서 첫 에피소드를 저장하면 여기에 나타나요.</p></div>;

  return (
    <div className="grid data">
      <div className="stack">
        <section className="card">
          <h2>데이터셋</h2>
          <ul className="pick">
            {datasets.map((d) => (
              <li key={d.id}>
                <button aria-pressed={d.id === dataset.id} onClick={() => { setPicked(d.id); setEpisodeId(null); }}>
                  <span>{d.name} {d.source === "sim" && <em className="tag">가상</em>}</span>
                  <small>{d.episodes}개 · {clock(d.duration)} · 검수 {d.reviewed}/{d.episodes}</small>
                </button>
              </li>
            ))}
          </ul>
        </section>
        <section className="card">
          <div className="row between">
            <h2>에피소드</h2>
            <select aria-label="검수 등급으로 거르기" value={filter} onChange={(e) => setFilter(e.target.value as Filter)}>
              <option value="ALL">전체</option>
              <option value="NONE">미검수</option>
              {GRADES.map((g) => <option key={g} value={g}>{GRADE_LABEL[g]}</option>)}
            </select>
          </div>
          <ul className="pick">
            {shown?.map((e) => (
              <li key={e.id}>
                <button aria-pressed={e.id === episode?.id} onClick={() => setEpisodeId(e.id)}>
                  <span>#{e.index} <em className={`grade ${e.grade ?? ""}`}>{e.grade ? GRADE_LABEL[e.grade] : "미검수"}</em></span>
                  <small>{clock(e.duration)} · {e.frames} 프레임</small>
                </button>
              </li>
            ))}
          </ul>
          {shown?.length === 0 && <p className="muted">조건에 맞는 에피소드가 없어요.</p>}
        </section>
      </div>
      {episode ? (
        <>
          <Player key={`p${episode.id}`} episode={episode} />
          <Review key={`r${episode.id}`} episode={episode} onChange={() => { reload(); reloadDatasets(); }} />
        </>
      ) : <p className="muted">에피소드를 선택해 주세요.</p>}
    </div>
  );
}

function Player({ episode }: { episode: Episode }) {
  const { data, error } = useFetch<Frames>(`/episodes/${episode.id}/frames`);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const end = data ? data.timestamp[data.timestamp.length - 1] : 0;

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.max(0, (now - last) / 1000) * speed; // 첫 프레임의 시각은 재생을 누른 때보다 이를 수 있다
      last = now;
      setT((v) => Math.min(v + dt, end));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, end]);
  useEffect(() => { if (playing && t >= end) setPlaying(false); }, [playing, t, end]);

  const i = data ? Math.min(data.timestamp.length - 1, Math.round((t / (end || 1)) * (data.timestamp.length - 1))) : 0;
  const at = (rows: number[][]): Pose => Object.fromEntries(data!.joints.map((n, k) => [n, rows[i][k]]));

  return (
    <div className="stack">
      <RobotView pose={data ? at(data.state) : null} ghost={data ? at(data.action) : null} caption={`에피소드 #${episode.index} 재생`} />
      {data && <EpisodeCameras episode={episode.id} names={data.cameras} index={i} />}
      <section className="card">
        {error && <p role="alert">{error}</p>}
        <div className="row">
          <button className="icon" disabled={!data} aria-label={playing ? "멈추기" : "재생"} onClick={() => { if (!playing && t >= end) setT(0); setPlaying(!playing); }}>
            {playing ? <Pause size={16} /> : <Play size={16} />}
          </button>
          <input className="grow" type="range" aria-label="재생 위치" min={0} max={end || 1} step={0.01} value={t} disabled={!data}
            onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} />
          <span className="num">{clock(t)} / {clock(end)}</span>
          <select aria-label="재생 속도" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {[0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}×</option>)}
          </select>
        </div>
        {data && <Signals data={data} index={i} />}
      </section>
    </div>
  );
}

/** 관절마다 작은 그래프 하나. 실선은 실제 위치, 점선은 목표. */
function Signals({ data, index }: { data: Frames; index: number }) {
  const { robot } = useConsole();
  const W = 300, H = 44;
  const plots = useMemo(() => data.joints.map((name, k) => {
    const s = data.state.map((r) => r[k]), a = data.action.map((r) => r[k]);
    let lo = Infinity, hi = -Infinity;
    for (const v of [...s, ...a]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const pad = Math.max(1, (hi - lo) * 0.08);
    const line = (v: number[]) => v.map((y, x) =>
      `${((x / Math.max(1, v.length - 1)) * W).toFixed(1)},${(H - ((y - lo + pad) / (hi - lo + 2 * pad)) * H).toFixed(1)}`).join(" ");
    return { name, state: line(s), action: line(a) };
  }), [data]);
  const x = (index / Math.max(1, data.timestamp.length - 1)) * W;
  return (
    <>
      <p className="legend"><span className="solid" /> 실제 위치 <span className="dash" /> 목표</p>
      <div className="signals">
        {plots.map((p, k) => {
          const joint = robot.joints.find((j) => j.name === p.name);
          return (
            <figure key={p.name}>
              <figcaption>{joint?.label ?? p.name}<b>{data.state[index][k].toFixed(0)}{joint?.unit === "%" ? "%" : "°"}</b></figcaption>
              <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden>
                <polyline className="action" points={p.action} />
                <polyline className="state" points={p.state} />
                <line x1={x} x2={x} y1={0} y2={H} />
              </svg>
            </figure>
          );
        })}
      </div>
    </>
  );
}

function Review({ episode, onChange }: { episode: Episode; onChange: () => void }) {
  const { run } = useConsole();
  const [pending, setPending] = useState<Grade | null>(null);
  const [reason, setReason] = useState(episode.reason ?? "");
  const [instruction, setInstruction] = useState(episode.instruction);
  const [tag, setTag] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);
  const grade = pending ?? episode.grade;

  const send = async (g: Grade, why?: string) => {
    if (await run(() => api(`/episodes/${episode.id}/review`, "PUT", { grade: g, reason: why }))) {
      setPending(null);
      if (g === "GOOD") setReason("");
      onChange();
    }
  };
  const choose = (g: Grade) => {
    if (g === "GOOD") {
      if (episode.reason && !window.confirm("좋음으로 바꾸면 적어 둔 이유가 지워져요. 바꿀까요?")) return;
      send(g);
    } else {
      setPending(g);
      requestAnimationFrame(() => box.current?.focus());
    }
  };
  const patch = async (body: Partial<Episode>) => { if (await run(() => api(`/episodes/${episode.id}`, "PATCH", body))) onChange(); };
  const saveInstruction = () => {
    const text = instruction.trim();
    if (!text) setInstruction(episode.instruction);
    else if (text !== episode.instruction) patch({ instruction: text });
  };
  const needsReason = grade === "UNCERTAIN" || grade === "BAD";
  const dirty = pending !== null || reason.trim() !== (episode.reason ?? "");

  return (
    <section className="card">
      <h2>검수 #{episode.index}</h2>
      <div className="segmented" role="group" aria-label="검수 등급">
        {GRADES.map((g) => <button key={g} className={g} aria-pressed={grade === g} onClick={() => choose(g)}>{GRADE_LABEL[g]}</button>)}
      </div>
      {needsReason && (
        <form onSubmit={(e) => { e.preventDefault(); send(grade!, reason); }}>
          <label>이유 (필수)
            <textarea ref={box} rows={2} maxLength={500} placeholder="예: 00:07에 물건을 떨어뜨림" value={reason} onChange={(e) => setReason(e.target.value)} />
          </label>
          <button className="primary" disabled={!reason.trim() || !dirty}>{dirty ? "이유와 함께 저장" : "저장됨"}</button>
        </form>
      )}
      <label>작업 지시문
        <textarea rows={3} maxLength={500} value={instruction} onChange={(e) => setInstruction(e.target.value)} onBlur={saveInstruction} />
      </label>
      <div>
        <div className="label">태그</div>
        <div className="tags">
          {episode.tags.map((x) => <button key={x} className="tag" aria-label={`${x} 태그 빼기`} onClick={() => patch({ tags: episode.tags.filter((y) => y !== x) })}>{x} ×</button>)}
        </div>
        <form onSubmit={(e) => { e.preventDefault(); if (tag.trim()) { patch({ tags: [...episode.tags, tag.trim()] }); setTag(""); } }}>
          <input aria-label="태그 추가" placeholder="태그를 적고 Enter" maxLength={40} value={tag} onChange={(e) => setTag(e.target.value)} />
        </form>
      </div>
      <p className="muted">지시문은 입력을 마치면, 태그는 바로 저장돼요.</p>
    </section>
  );
}
