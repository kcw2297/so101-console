import { useEffect, useState } from "react";
import { navigate, useConsole } from "../App";
import { api, type Job, type RunRecord, type SavedPose, useFetch } from "../api";
import { LiveCameras } from "../Cameras";
import { RobotView } from "../RobotView";
import { RunHistory } from "../RunHistory";

export function Inference() {
  const { live, mine, run, claim } = useConsole();
  const { data: jobs } = useFetch<Job[]>("/training");
  const { data: poses } = useFetch<SavedPose[]>("/poses");
  const { data: runs, reload } = useFetch<RunRecord[]>("/runs?kind=policy", 3000);
  const models = jobs?.flatMap((j) => [...j.checkpoints].reverse().map((step) => ({ key: `${j.id}:${step}`, name: j.name, step, guide: j.kind === "act" ? j.first_episode : undefined }))) ?? [];
  const [picked, setPicked] = useState(() => sessionStorage.getItem("checkpoint") ?? "");
  const [seconds, setSeconds] = useState(20);
  const [opening, setOpening] = useState(false); // ACT는 모델을 여는 데 수십 초가 걸린다
  const [pose, setPose] = useState<number | null>(null); // null이면 아직 고르지 않음, 0이면 지금 자세
  const model = models.find((m) => m.key === picked) ?? models[0];
  const poseId = pose ?? poses?.[0]?.id ?? 0;
  const task = live?.task ?? null;
  const running = task?.kind === "policy";
  useEffect(() => { if (!running) reload(); }, [running, reload]);

  const blocked = !live ? "로봇과 연결이 끊겼어요."
    : task ? `'${task.title}' 실행 중이에요.`
    : !mine ? "제어를 시작하면 실행할 수 있어요."
    : live.recording ? "기록을 저장하거나 버린 뒤에 실행할 수 있어요."
    : live.teleop ? "텔레오퍼레이션을 끄면 실행할 수 있어요."
    : !live.powered ? "위에서 로봇팔의 힘을 켜면 움직일 수 있어요."
    : null;

  return (
    <div className="grid control">
      <div className="stack">
      <RobotView pose={live?.position ?? null} ghost={live?.target} caption={running ? "파란 그림자는 모델이 정한 목표" : "실시간"}>
        {running && <div className="rec" role="status">{task.title} · {task.elapsed.toFixed(0)} / {task.seconds}초</div>}
      </RobotView>
      <LiveCameras guide={model?.guide} />
      </div>
      <div className="stack">
        <section className="card">
          <h2>모델 실행</h2>
          {jobs && models.length === 0 ? (
            <p>저장된 모델이 없어요. <button onClick={() => navigate("/training")}>학습하러 가기</button></p>
          ) : (
            <form onSubmit={(e) => {
              e.preventDefault();
              const [job_id, step] = model.key.split(":").map(Number);
              setOpening(true);
              run(() => api("/inference/start", "POST", { job_id, step, seconds, pose_id: poseId || null })).then(() => setOpening(false));
            }}>
              <label>체크포인트
                <select value={model?.key ?? ""} onChange={(e) => { setPicked(e.target.value); sessionStorage.setItem("checkpoint", e.target.value); }}>
                  {models.map((m) => <option key={m.key} value={m.key}>{m.name} · {m.step.toLocaleString()} step</option>)}
                </select>
              </label>
              <label>시작 자세
                <select value={poseId} onChange={(e) => setPose(Number(e.target.value))}>
                  <option value={0}>지금 자세에서 바로</option>
                  {poses?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                </select>
              </label>
              <label>실행 시간 (초)
                <input type="number" required min={1} max={600} value={seconds || ""} onChange={(e) => setSeconds(Number(e.target.value))} />
              </label>
              <p className="muted">{blocked ?? "실행하면 로봇이 스스로 움직여요. 언제든 위의 정지를 누를 수 있어요."}</p>
              {live && !live.owner
                ? <button type="button" className="primary big" onClick={claim}>제어 시작</button>
                : <button className="primary big" disabled={!!blocked || !model || opening}>{opening ? "모델을 여는 중" : "실행"}</button>}
            </form>
          )}
          {running && <button className="danger big" onClick={() => run(() => api("/robot/stop", "POST"))}>실행 멈추기</button>}
        </section>
        <section className="card">
          <h2>실행 기록</h2>
          <RunHistory runs={runs} empty="모델을 실행하면 결과가 여기에 남아요." />
        </section>
      </div>
    </div>
  );
}
