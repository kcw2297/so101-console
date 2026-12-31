import { useEffect, useState } from "react";
import { navigate, useConsole } from "../App";
import { api, type Dataset, type Job, type RunRecord, useFetch } from "../api";
import { LiveCameras } from "../Cameras";
import { RobotView } from "../RobotView";
import { RunHistory } from "../RunHistory";

type Info = { demos: number; counts: Record<string, { good: number; all: number }> };

/** 시연을 스스로 모으거나, 모델을 시험하면서 그 결과를 데이터로 남긴다. 한 번에 한 번씩, 사람이 누를 때만 움직인다. */
export function Collect() {
  const { live, mine, run, claim, robot } = useConsole();
  const { data: datasets } = useFetch<Dataset[]>("/datasets");
  const { data: jobs } = useFetch<Job[]>("/training");
  const { data: runs, reload } = useFetch<RunRecord[]>("/runs?kind=collect", 3000);
  const [picked, setPicked] = useState(0);
  const [how, setHow] = useState(""); // 비어 있으면 시연을 옮겨서, 아니면 "학습:step" 모델로
  const [opening, setOpening] = useState(false);
  const usable = datasets?.filter((d) => d.source === robot.kind) ?? [];
  const dataset = usable.find((d) => d.id === picked) ?? usable[0];
  const { data: info, reload: reloadInfo } = useFetch<Info>(dataset ? `/collect?dataset_id=${dataset.id}` : null);
  const models = jobs?.filter((j) => j.kind === "act").flatMap((j) => [...j.checkpoints].reverse().map((s) => ({ key: `${j.id}:${s}`, label: `${j.name} · ${s.toLocaleString()} step` }))) ?? [];
  const task = live?.task ?? null;
  const running = task?.kind === "collect";
  const last = runs?.[0]?.id;
  useEffect(() => { if (!running) reload(); }, [running, reload]);
  useEffect(() => {
    const timer = setTimeout(reloadInfo, 1500); // 판정이 난 뒤에 파일을 저장한다
    return () => clearTimeout(timer);
  }, [last, reloadInfo]);

  const blocked = !live ? "로봇과 연결이 끊겼어요."
    : task ? "휴지를 넣고 팔이 접힐 때까지 손을 넣지 마세요."
    : !mine ? "제어를 시작하면 실행할 수 있어요."
    : live.recording ? "기록을 저장하거나 버린 뒤에 실행할 수 있어요."
    : live.teleop ? "텔레오퍼레이션을 끄면 실행할 수 있어요."
    : !live.powered ? "위에서 로봇팔의 힘을 켜면 움직일 수 있어요."
    : info && !info.demos ? "본보기로 쓸 시연이 없어요. 손목 카메라로 집고 놓는 모습을 먼저 기록해 주세요."
    : null;

  return (
    <div className="grid control">
      <div className="stack">
        <RobotView pose={live?.position ?? null} ghost={live?.target} caption="실시간">
          {running && <div className="rec" role="status">{task.note}</div>}
        </RobotView>
        <LiveCameras />
      </div>
      <div className="stack">
        <section className="card">
          <h2>한 번 모으기</h2>
          {datasets && !dataset ? (
            <p>먼저 사람이 보여 준 시연이 필요해요. <button onClick={() => navigate("/record")}>기록하러 가기</button></p>
          ) : (
            <form onSubmit={(e) => {
              e.preventDefault();
              const [job_id, step] = how ? how.split(":").map(Number) : [null, null];
              setOpening(true);
              run(() => api("/collect/start", "POST", { dataset_id: dataset!.id, job_id, step })).then(() => setOpening(false));
            }}>
              <label>데이터셋
                <select value={dataset?.id ?? 0} onChange={(e) => setPicked(Number(e.target.value))}>
                  {usable.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.episodes}개)</option>)}
                </select>
              </label>
              <label>움직이는 방법
                <select value={how} onChange={(e) => setHow(e.target.value)}>
                  <option value="">시연을 휴지 자리로 옮겨서</option>
                  {models.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
                </select>
              </label>
              <p className="muted">{blocked ?? "팔에서 손을 떼고 누르세요. 휴지를 찾아 한 번 넣고, 성공했는지 판정해 저장해요. 다음 한 번은 휴지를 제자리에 놓고 다시 누르세요."}</p>
              {live && !live.owner
                ? <button type="button" className="primary big" onClick={claim}>제어 시작</button>
                : <button className="primary big" disabled={!!blocked || !dataset || opening}>{opening ? "준비하는 중" : "한 번 실행"}</button>}
            </form>
          )}
          {running && <button className="danger big" onClick={() => run(() => api("/robot/stop", "POST"))}>멈추기</button>}
        </section>
        {info && (
          <section className="card">
            <h2>지금까지</h2>
            <dl className="checks">
              <div><dt>본보기 시연</dt><dd>{info.demos}개</dd></div>
              {Object.entries(info.counts).map(([name, c]) => <div key={name}><dt>{name}</dt><dd>{c.all}번 중 {c.good}번 성공</dd></div>)}
            </dl>
            <p className="muted">성공은 좋음, 실패는 나쁨으로 저장돼요. 학습할 때 등급으로 골라 쓰고, 잘못된 판정은 데이터셋에서 고칠 수 있어요.</p>
          </section>
        )}
        <section className="card">
          <h2>실행 기록</h2>
          <RunHistory runs={runs} empty="한 번 실행하면 결과가 여기에 남아요." />
        </section>
      </div>
    </div>
  );
}
