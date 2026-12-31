import { useCallback, useEffect, useState } from "react";
import { navigate, useConsole } from "../App";
import { api, clock, type Dataset, useFetch } from "../api";
import { LiveCameras } from "../Cameras";
import { RobotView } from "../RobotView";

const DATASET_NAME = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const stored = () => {
  try { return JSON.parse(sessionStorage.getItem("record-form") ?? ""); } catch { return null; }
};

export function Record() {
  const { live, mine, run, claim, robot } = useConsole();
  const { data: datasets, reload } = useFetch<Dataset[]>("/datasets");
  const [form, setForm] = useState<{ dataset: string; instruction: string; tags: string }>(
    () => stored() ?? { dataset: "", instruction: "", tags: "" },
  );
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  useEffect(() => sessionStorage.setItem("record-form", JSON.stringify(form)), [form]);

  const rec = live?.recording ?? null;
  const phase = rec?.phase ?? "ready";
  const nameOk = DATASET_NAME.test(form.dataset);
  const existing = datasets?.find((d) => d.name === form.dataset);
  const ready = !!live && mine && live.following && nameOk && !!form.instruction.trim();

  const act = useCallback(async (action: () => Promise<unknown>) => {
    if (busy) return false;
    setBusy(true);
    const ok = await run(action);
    setBusy(false);
    return ok;
  }, [busy, run]);

  const start = useCallback(() => {
    setSaved(null);
    return act(() => api("/record/start", "POST", {
      dataset: form.dataset, instruction: form.instruction.trim(),
      tags: form.tags.split(",").map((t) => t.trim()).filter(Boolean),
    }));
  }, [act, form]);
  const finish = useCallback(() => act(() => api("/record/finish", "POST")), [act]);

  const save = async (next: boolean) => {
    let index = 0;
    const dataset = rec!.dataset;
    const ok = await act(async () => { index = (await api<{ index: number }>("/record/save", "POST")).index; });
    if (!ok) return;
    setSaved(`${dataset} #${index} 저장했어요.`);
    reload();
    if (next) await run(() => api("/record/start", "POST", {
      dataset: form.dataset, instruction: form.instruction.trim(),
      tags: form.tags.split(",").map((t) => t.trim()).filter(Boolean),
    }));
  };

  // Space로 시작과 종료. 글자를 입력하거나 버튼에 초점이 있을 때는 끼어들지 않는다.
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || (e.target as HTMLElement).closest("input, textarea, button, select, a, dialog")) return;
      if (phase === "ready" && ready) { e.preventDefault(); start(); }
      if (phase === "recording" && mine) { e.preventDefault(); finish(); }
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, [phase, ready, mine, start, finish]);

  const steps: [string, boolean][] = [
    ["제어 권한 가져오기", mine],
    ...(robot.needs_power ? [["로봇팔 힘 켜기", !!live?.powered] as [string, boolean]] : []),
    ["텔레오퍼레이션 켜기", !!live?.following],
    ["데이터셋과 지시문 입력", nameOk && !!form.instruction.trim()],
  ];

  return (
    <div className="grid control">
      <div className="stack">
      <RobotView pose={live?.position ?? null} caption={!live?.teleop ? "텔레오퍼레이션 꺼짐" : live.following ? "텔레오퍼레이션 켜짐" : "리더암에 자세를 맞추는 중"}>
        {rec && (
          <div className={`rec ${phase}`} role="status">
            {phase === "recording" ? "● 기록 중" : phase === "saving" ? "저장 중" : "검토 대기"} {clock(rec.seconds)} · {rec.frames} 프레임
          </div>
        )}
      </RobotView>
      <LiveCameras />
      </div>
      <div className="stack">
        <section className="card">
          <h2>준비</h2>
          <ol className="steps">
            {steps.map(([t, ok]) => <li key={t} data-done={ok || undefined}>{t}{ok && <span className="sr"> 완료</span>}</li>)}
          </ol>
          <div className="row">
            {live && !live.owner && <button className="primary" onClick={claim}>제어 시작</button>}
            <button disabled={!mine || !live?.powered || !!live.task || phase === "recording"} onClick={() => run(() => api("/robot/teleop", "POST", { on: !live?.teleop }))}>
              텔레오퍼레이션 {live?.teleop ? "끄기" : "켜기"}
            </button>
          </div>
          <p className="muted">{robot.kind === "sim" ? "가상 리더암이 물건을 집어 옮기는 동작을 반복해요. 실제 로봇에서는 손으로 잡은 리더암을 따라가요."
            : "켜면 팔로워암이 리더암의 자세로 천천히 다가가요. 그리퍼가 한 번 움직이면 그때부터 따라가요."}</p>
        </section>
        <section className="card">
          <h2>기록할 작업</h2>
          <label>데이터셋 이름
            <input list="datasets" placeholder="tissue_to_box" value={form.dataset} disabled={!!rec} aria-invalid={!!form.dataset && !nameOk}
              onChange={(e) => setForm({ ...form, dataset: e.target.value })} />
          </label>
          <datalist id="datasets">{datasets?.map((d) => <option key={d.id} value={d.name} />)}</datalist>
          <small className="muted">
            {form.dataset && !nameOk ? "영문, 숫자, -, _만 쓸 수 있어요." : existing ? `이어서 기록해요. 지금 ${existing.episodes}개 있어요.` : "같은 이름을 쓰면 에피소드가 이어져요."}
          </small>
          <label>작업 지시문
            <textarea rows={2} maxLength={500} placeholder="휴지를 집어 흰 상자에 넣기" value={form.instruction} disabled={!!rec}
              onChange={(e) => setForm({ ...form, instruction: e.target.value })} />
          </label>
          <label>태그 (선택, 쉼표로 구분)
            <input value={form.tags} disabled={!!rec} onChange={(e) => setForm({ ...form, tags: e.target.value })} />
          </label>
        </section>
        <section className="card" aria-live="polite">
          {phase === "ready" && <button className="primary big" disabled={!ready || busy} onClick={start}>기록 시작 <kbd>Space</kbd></button>}
          {phase === "recording" && <button className="danger big" disabled={!mine || busy} onClick={finish}>기록 끝내기 <kbd>Space</kbd></button>}
          {(phase === "review" || phase === "saving") && (
            <>
              <p><strong>{rec!.dataset}</strong> · {clock(rec!.seconds)} · {rec!.frames} 프레임</p>
              {rec!.problem && <p className="BAD">{rec!.problem}</p>}
              <div className="row">
                <button className="primary" disabled={!mine || busy || phase === "saving"} onClick={() => save(false)}>저장</button>
                <button disabled={!ready || busy || phase === "saving"} onClick={() => save(true)}>저장하고 다음 기록</button>
                <button disabled={!mine || busy || phase === "saving"} onClick={() => window.confirm("이 기록을 버릴까요? 되돌릴 수 없어요.") && act(() => api("/record/discard", "POST"))}>버리기</button>
              </div>
              {!mine && <p className="muted">제어 권한이 있는 사람이 저장하거나 버릴 수 있어요.</p>}
            </>
          )}
          {saved && phase === "ready" && <p className="row between">{saved}<button onClick={() => navigate("/datasets")}>검수하러 가기</button></p>}
        </section>
      </div>
    </div>
  );
}
