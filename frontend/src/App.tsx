import { Bot, Clapperboard, Database, GitBranch, Hand, KeyRound, LayoutDashboard, OctagonX, Play, Repeat, Zap } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { accessCode, api, type RobotInfo, type Telemetry, useFetch, useTelemetry } from "./api";
import { Power } from "./Power";
import { Agent } from "./pages/Agent";
import { Collect } from "./pages/Collect";
import { Control } from "./pages/Control";
import { Dashboard } from "./pages/Dashboard";
import { Datasets } from "./pages/Datasets";
import { Inference } from "./pages/Inference";
import { Record } from "./pages/Record";
import { Training } from "./pages/Training";

type Ctx = {
  robot: RobotInfo;
  live: Telemetry | null;
  mine: boolean;
  /** 요청을 보내고 실패하면 이유를 알려 준다. 성공하면 true. */
  run: (action: () => Promise<unknown>) => Promise<boolean>;
  claim: () => void;
};
const ConsoleContext = createContext<Ctx>(null!);
export const useConsole = () => useContext(ConsoleContext);

const MENU = [
  { path: "/", label: "대시보드", icon: LayoutDashboard, page: Dashboard },
  { path: "/control", label: "제어", icon: Hand, page: Control, group: "로봇" },
  { path: "/record", label: "기록", icon: Clapperboard, page: Record, group: "데이터" },
  { path: "/collect", label: "자동 수집", icon: Repeat, page: Collect },
  { path: "/datasets", label: "데이터셋", icon: Database, page: Datasets },
  { path: "/training", label: "학습", icon: Zap, page: Training, group: "AI" },
  { path: "/inference", label: "추론", icon: Play, page: Inference },
  { path: "/agent", label: "에이전트", icon: GitBranch, page: Agent },
] as const;

export function navigate(to: string) {
  history.pushState(null, "", to);
  dispatchEvent(new PopStateEvent("popstate"));
}

export function App() {
  const [path, setPath] = useState(location.pathname);
  const { data: robot, error, reload } = useFetch<RobotInfo>("/robot");
  const live = useTelemetry();
  const [toast, setToast] = useState<string | null>(null);
  const timer = useRef(0);
  const [asking, setAsking] = useState<"name" | "code" | null>(null);
  const { data: access, reload: reloadAccess } = useFetch<{ required: boolean; granted: boolean }>("/access");
  const viewOnly = !!access?.required && !access.granted;

  useEffect(() => {
    const on = () => setPath(location.pathname);
    addEventListener("popstate", on);
    return () => removeEventListener("popstate", on);
  }, []);

  const run = useCallback(async (action: () => Promise<unknown>) => {
    try {
      await action();
      setToast(null);
      return true;
    } catch (e) {
      setToast((e as Error).message);
      clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setToast(null), 5000);
      return false;
    }
  }, []);

  const claimAs = (name: string) => run(() => api("/robot/claim", "POST", { name }));
  const claim = () => {
    if (viewOnly) return setAsking("code");
    const name = localStorage.getItem("name");
    if (name) claimAs(name);
    else setAsking("name");
  };

  if (!robot)
    return (
      <div className="splash">
        <Bot size={32} />
        <p>{error ?? "콘솔을 여는 중이에요"}</p>
        {error && <button onClick={reload}>다시 연결</button>}
      </div>
    );

  const current = MENU.find((m) => m.path === path) ?? MENU[0];
  const Page = current.page;
  const mine = !!live?.owner?.mine;
  const moving = live && live.powered && (live.teleop || live.task || robot.joints.some((j) => Math.abs(live.target[j.name] - live.position[j.name]) > 1));

  return (
    <ConsoleContext.Provider value={{ robot, live, mine, run, claim }}>
      <div className="shell">
        <aside>
          <div className="brand"><Bot size={20} /> SO-101 Console</div>
          <nav aria-label="주 메뉴">
            {MENU.map((m) => (
              <div key={m.label}>
                {"group" in m && <div className="nav-group">{m.group}</div>}
                  <a
                    href={m.path}
                    className="nav-item"
                    aria-current={m === current ? "page" : undefined}
                    onClick={(e) => {
                      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
                      e.preventDefault();
                      navigate(m.path);
                    }}
                  >
                    <m.icon size={16} />{m.label}
                  </a>
              </div>
            ))}
          </nav>
          <p className="version">v0.3.0 · 학습용 프로젝트</p>
        </aside>
        <div className="content">
          {robot.notice && <p className="notice">{robot.notice}</p>}
          <header>
            <span className={`dot ${live ? (live.fault ? "bad" : "good") : ""}`} />
            <strong>{robot.name}</strong>
            <span className="muted">
              {!live ? "연결 끊김 · 다시 연결하는 중" : !live.owner ? "사용 중인 사람 없음" : mine ? "내가 제어 중" : `${live.owner.name} 님이 제어 중`}
            </span>
            {live && !live.owner && <button onClick={claim}>제어 시작</button>}
            <Power />
            {mine && !(robot.needs_power && live?.powered) && <button onClick={() => run(() => api("/robot/release", "POST"))}>제어 놓기</button>}
            {viewOnly && <button onClick={() => setAsking("code")}><KeyRound size={14} /> 보기 전용 · 접속 코드</button>}
            <button className="stop" disabled={!live} onClick={() => run(() => api("/robot/stop", "POST"))}>
              <OctagonX size={16} /> 정지{moving ? " · 움직이는 중" : ""}
            </button>
          </header>
          {live?.fault && (
            <div className="banner" role="alert">
              <span>{robot.needs_power ? live.fault : `로봇 제어에 오류가 났어요: ${live.fault}`}</span>
              {mine && <button onClick={() => run(() => api("/robot/recover", "POST"))}>확인했어요, 다시 하기</button>}
            </div>
          )}
          <main>
            <h1>{current.label}</h1>
            <Page />
          </main>
        </div>
        {toast && <div className="toast" role="alert">{toast}</div>}
        {asking === "name" && (
          <AskDialog
            title="누가 제어하나요?" label="이름" action="제어 시작" maxLength={40}
            text="한 번에 한 사람만 로봇을 움직일 수 있어요. 다른 사람 화면에 이 이름이 보여요."
            onClose={() => setAsking(null)}
            onDone={async (name) => {
              localStorage.setItem("name", name);
              claimAs(name);
              return null;
            }}
          />
        )}
        {asking === "code" && (
          <AskDialog
            title="접속 코드" label="코드" action="확인" maxLength={200} secret
            text="보기는 누구나 할 수 있어요. 로봇을 움직이거나 데이터를 바꾸려면 코드가 필요해요."
            onClose={() => setAsking(null)}
            onDone={async (code) => {
              accessCode.set(code);
              const ok = await api<{ granted: boolean }>("/access").then((a) => a.granted, () => null);
              reloadAccess();
              return ok ? null : ok === null ? "서버에 연결하지 못했어요." : "코드가 맞지 않아요.";
            }}
          />
        )}
      </div>
    </ConsoleContext.Provider>
  );
}

type AskProps = {
  title: string; text: string; label: string; action: string; maxLength: number; secret?: boolean;
  onClose: () => void;
  /** 문제가 있으면 이유를, 없으면 null을 돌려준다. */
  onDone: (value: string) => Promise<string | null>;
};
function AskDialog({ title, text, label, action, maxLength, secret, onClose, onDone }: AskProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => ref.current?.showModal(), []);
  return (
    <dialog ref={ref} onClose={onClose}>
      <form onSubmit={async (e) => {
        e.preventDefault();
        const problem = await onDone(value.trim());
        setError(problem);
        if (!problem) ref.current?.close();
      }}>
        <h2>{title}</h2>
        <p className="muted">{text}</p>
        <label>{label}
          <input type={secret ? "password" : "text"} value={value} maxLength={maxLength} autoFocus aria-invalid={!!error} onChange={(e) => setValue(e.target.value)} />
        </label>
        {error && <p role="alert" className="BAD">{error}</p>}
        <div className="row end">
          <button type="button" onClick={() => ref.current?.close()}>취소</button>
          <button className="primary" disabled={!value.trim()}>{action}</button>
        </div>
      </form>
    </dialog>
  );
}
