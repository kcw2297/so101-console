import { useConsole } from "../App";
import { ago, gb, type System, useFetch } from "../api";
import { LiveCameras } from "../Cameras";
import { RobotView } from "../RobotView";

export function Dashboard() {
  const { robot, live } = useConsole();
  const { data: sys } = useFetch<System>("/system", 3000);
  const hot = live && Math.max(...Object.values(live.temperature));
  const checks: [string, string, "good" | "bad" | ""][] = [
    ["서버 연결", live ? "정상" : "끊김", live ? "good" : "bad"],
    ["제어 루프", sys ? (sys.loop_ok ? "정상" : "멈춤") : "확인 중", sys ? (sys.loop_ok ? "good" : "bad") : ""],
    ...(robot.needs_power ? [
      ["모터 전압", live?.arm.volts ? `${live.arm.volts.toFixed(1)} V` : "알 수 없음", live?.arm.volts ? "good" : ""],
      ["리더암", live?.arm.leader ? "정상" : "연결 안 됨", live?.arm.leader ? "good" : "bad"],
    ] as [string, string, "good" | "bad" | ""][] : []),
    ["모터 온도", hot === null ? "알 수 없음" : `최고 ${hot.toFixed(0)}°C`, hot === null ? "" : hot < 60 ? "good" : "bad"],
    ["카메라", robot.cameras.length ? `${robot.cameras.length}대` : robot.kind === "sim" ? "가상 로봇에는 없음" : "없음", ""],
  ];
  const job = live?.recording
    ? `${live.recording.dataset} ${live.recording.phase === "recording" ? "기록 중" : "저장 대기"} · ${live.recording.seconds}초`
    : live?.task ? `${live.task.title} ${live.task.waiting ? "일시정지" : "실행 중"} · ${live.task.elapsed.toFixed(0)}초`
    : live?.teleop ? "텔레오퍼레이션 중" : "진행 중인 작업이 없어요";

  return (
    <div className="grid dash">
      <div className="stack">
        <RobotView pose={live?.position ?? null} ghost={live?.target} caption={live ? "실시간" : "연결 끊김"} />
        <LiveCameras />
      </div>
      <div className="stack">
        <section className="card">
          <h2>로봇 상태</h2>
          <dl className="checks">
            {checks.map(([k, v, s]) => (
              <div key={k}><dt><span className={`dot ${s}`} />{k}</dt><dd>{v}</dd></div>
            ))}
          </dl>
        </section>
        <section className="card">
          <h2>진행 중 작업</h2>
          <p>{live ? job : "연결되면 표시돼요"}</p>
        </section>
        <section className="card">
          <h2>서버 자원</h2>
          {sys ? (
            <>
              <Meter label="CPU" ratio={sys.cpu / 100} text={`${sys.cpu.toFixed(0)}%`} />
              <Meter label="메모리" ratio={sys.memory.used / sys.memory.total} text={`${gb(sys.memory.used)} / ${gb(sys.memory.total)} GB`} />
              <Meter label="저장소" ratio={sys.disk.used / sys.disk.total} text={`${gb(sys.disk.used)} / ${gb(sys.disk.total)} GB`} />
            </>
          ) : <p className="muted">불러오는 중이에요</p>}
        </section>
        <section className="card">
          <h2>최근 활동</h2>
          {sys?.activities.length ? (
            <ul className="activity">
              {sys.activities.map((a) => <li key={a.id}>{a.message}<small>{ago(a.created_at)}</small></li>)}
            </ul>
          ) : <p className="muted">기록, 검수, 학습, 실행을 하면 여기에 남아요.</p>}
        </section>
      </div>
    </div>
  );
}

function Meter({ label, ratio, text }: { label: string; ratio: number; text: string }) {
  return (
    <div className="meter">
      <span>{label}</span><span>{text}</span>
      <progress aria-label={label} value={ratio} max={1} />
    </div>
  );
}
