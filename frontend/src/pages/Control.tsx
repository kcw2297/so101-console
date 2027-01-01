import { Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { useConsole } from "../App";
import { api, type Pose, type SavedPose, useFetch } from "../api";
import { LiveCameras } from "../Cameras";
import { RobotView } from "../RobotView";

export function Control() {
  const { robot, live, mine, run, claim } = useConsole();
  const { data: poses, reload } = useFetch<SavedPose[]>("/poses");
  const [draft, setDraft] = useState<Pose | null>(null);
  const [name, setName] = useState("");

  // 처음 연결됐을 때 한 번, 현재 자세에서 시작한다.
  useEffect(() => {
    if (!draft && live) setDraft(live.position);
  }, [draft, live]);

  const blocked = !live ? "로봇과 연결이 끊겼어요." : live.teleop ? "텔레오퍼레이션을 끄면 포즈를 실행할 수 있어요." : live.task ? `'${live.task.title}' 실행이 끝나면 포즈를 실행할 수 있어요.` : !mine ? "제어를 시작하면 로봇을 움직일 수 있어요." : !live.powered ? "위에서 로봇팔의 힘을 켜면 움직일 수 있어요." : null;

  return (
    <div className="grid control">
      <div className="stack">
        <RobotView pose={live?.position ?? null} ghost={draft} caption="파란 그림자는 아직 실행하지 않은 자세" />
        <LiveCameras />
      </div>
      <div className="stack">
        <section className="card">
          <div className="row between">
            <h2>관절</h2>
            <button disabled={!live} onClick={() => live && setDraft(live.position)}>현재 자세 읽기</button>
          </div>
          {draft && robot.joints.map((j) => (
            <label key={j.name} className="joint">
              <span>{j.label}</span>
              <input
                type="range" min={j.lower} max={j.upper} step={0.1} value={draft[j.name]}
                onChange={(e) => setDraft({ ...draft, [j.name]: Number(e.target.value) })}
              />
              <output>{draft[j.name].toFixed(0)}{j.unit === "deg" ? "°" : "%"}</output>
              <small>{live ? `현재 ${live.position[j.name].toFixed(0)}` : "—"}</small>
            </label>
          ))}
          <div className="row between">
            <span className="muted">{blocked ?? "실행하면 로봇이 움직여요. 주변을 먼저 확인해 주세요."}</span>
            {live && !live.owner && !live.teleop
              ? <button className="primary" onClick={claim}>제어 시작</button>
              : <button className="primary" disabled={!!blocked || !draft} onClick={() => run(() => api("/robot/pose", "POST", { joints: draft }))}>포즈 실행</button>}
          </div>
        </section>
        <section className="card">
          <h2>저장된 포즈</h2>
          <p className="muted">불러오기는 값만 가져와요. 로봇은 포즈 실행을 눌러야 움직여요.</p>
          <ul className="list">
            {poses?.map((p) => (
              <li key={p.id}>
                <span>{p.name}</span>
                <button onClick={() => setDraft(p.joints)}>불러오기</button>
                <button className="icon" aria-label={`${p.name} 삭제`} onClick={() => confirmDelete(p) && run(() => api(`/poses/${p.id}`, "DELETE")).then(reload)}>
                  <Trash2 size={15} />
                </button>
              </li>
            ))}
          </ul>
          <form className="row" onSubmit={async (e) => {
            e.preventDefault();
            if (await run(() => api("/poses", "POST", { name, joints: draft }))) { setName(""); reload(); }
          }}>
            <input aria-label="새 포즈 이름" placeholder="새 포즈 이름" maxLength={40} value={name} onChange={(e) => setName(e.target.value)} />
            <button disabled={!name.trim() || !draft}>지금 값 저장</button>
          </form>
        </section>
      </div>
    </div>
  );
}

const confirmDelete = (p: SavedPose) => window.confirm(`'${p.name}' 포즈를 삭제할까요?`);
