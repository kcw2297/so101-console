import { useCallback, useEffect, useState } from "react";

export type Pose = Record<string, number>;
export type JointInfo = { name: string; label: string; lower: number; upper: number; unit: string };
export type RobotInfo = {
  name: string; kind: string; fps: number; notice: string | null; joints: JointInfo[]; needs_power: boolean; cameras: string[];
};
export type SavedPose = { id: number; name: string; joints: Pose };
export type Telemetry = {
  position: Pose;
  target: Pose;
  temperature: Pose;
  teleop: boolean;
  /** 리더암에 자세를 맞추고 따라가기 시작했는가 */
  following: boolean;
  powered: boolean;
  arm: { mode?: string; volts?: number | null; leader?: boolean };
  owner: { name: string; mine: boolean } | null;
  recording: { dataset: string; phase: "recording" | "review" | "saving"; frames: number; seconds: number; problem: string | null } | null;
  task: TaskState | null;
  fault: string | null;
};
export type TaskState = {
  kind: "policy" | "plan" | "collect"; title: string; elapsed: number; paused: boolean; note?: string;
  seconds?: number;
  plan_id?: number; block?: string; round?: number; repeat?: number; waiting?: boolean;
  variables?: Record<string, number | boolean>;
};
export type JobStatus = "queued" | "training" | "completed" | "stopped" | "failed";
export type Job = {
  id: number; name: string; dataset: string; episodes: number; first_episode: number; grades: string[]; steps: number; batch_size: number;
  learning_rate: number; save_every: number; status: JobStatus; error: string | null; checkpoints: number[];
  kind: "small" | "act";
  remote: { gpu: string; price: number | null; max_hours: number; model_repo: string | null; augment: boolean | null; phase: string | null } | null;
  created_at: string; started_at: string | null; finished_at: string | null;
};
export type Gpu = { id: string; name: string; memory: number; price: number; availability: string };
export type Metric = { step: number; loss: number; val_loss?: number; elapsed: number };
export type RunRecord = {
  id: number; title: string; status: "completed" | "stopped" | "failed"; message: string | null; seconds: number;
  log: { t: number; block: string; round: number; text: string }[]; created_at: string;
};
export const RUN_LABEL = { completed: "완료", stopped: "정지", failed: "실패" };
export type Dataset = {
  id: number; name: string; source: string; fps: number; episodes: number; duration: number; reviewed: number;
};
export type Grade = "GOOD" | "UNCERTAIN" | "BAD";
export type Episode = {
  id: number; dataset_id: number; index: number; instruction: string; tags: string[]; frames: number;
  duration: number; grade: Grade | null; reason: string | null; created_at: string;
};
export type Frames = { joints: string[]; cameras: string[]; state: number[][]; action: number[][]; timestamp: number[] };
export type System = {
  cpu: number;
  memory: { used: number; total: number };
  disk: { used: number; total: number };
  loop_ok: boolean;
  activities: { id: number; message: string; created_at: string }[];
};

// 탭마다 다른 조작자로 본다. 새로고침해도 권한이 유지되도록 sessionStorage에 둔다.
export const clientId = (() => {
  const saved = sessionStorage.getItem("client-id");
  if (saved) return saved;
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const id = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  sessionStorage.setItem("client-id", id);
  return id;
})();

export const accessCode = {
  get: () => localStorage.getItem("access-code") ?? "",
  set: (code: string) => localStorage.setItem("access-code", code),
};

export async function api<T = void>(path: string, method = "GET", body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers: { "X-Client-Id": clientId, "X-Access-Code": encodeURIComponent(accessCode.get()), ...(body !== undefined && { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("서버에 연결하지 못했어요. 서버가 켜져 있는지 확인해 주세요.");
  }
  if (!res.ok) {
    const data = await res.json().catch(() => null);
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : res.status === 422 ? "입력한 값을 확인해 주세요." : `요청이 실패했어요 (${res.status})`);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

/** 서버가 보내는 로봇 상태. 연결이 끊기면 null이 되어 화면이 옛 값을 현재 값처럼 보여 주지 않는다. */
export function useTelemetry(): Telemetry | null {
  const [data, setData] = useState<Telemetry | null>(null);
  useEffect(() => {
    let ws: WebSocket;
    let retry: number;
    let watchdog: number;
    let closed = false;
    const open = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${scheme}://${location.host}/ws?client_id=${clientId}`);
      ws.onmessage = (e) => {
        setData(JSON.parse(e.data));
        clearTimeout(watchdog);
        watchdog = window.setTimeout(() => setData(null), 2000);
      };
      ws.onclose = () => {
        clearTimeout(watchdog);
        if (closed) return;
        setData(null);
        retry = window.setTimeout(open, 1000);
      };
    };
    open();
    return () => {
      closed = true;
      clearTimeout(retry);
      clearTimeout(watchdog);
      ws.close();
    };
  }, []);
  return data;
}

export function useFetch<T>(path: string | null, everyMs?: number) {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string | null }>({ path, data: null, error: null });
  const [version, setVersion] = useState(0);
  useEffect(() => {
    if (!path) return;
    let live = true;
    const load = () =>
      api<T>(path)
        .then((data) => live && setState({ path, data, error: null }))
        .catch((e: Error) => live && setState((s) => ({ path, data: s.path === path ? s.data : null, error: e.message })));
    load();
    const timer = everyMs ? setInterval(load, everyMs) : undefined;
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [path, version, everyMs]);
  const reload = useCallback(() => setVersion((v) => v + 1), []);
  const current = state.path === path;
  return { data: current ? state.data : null, error: current ? state.error : null, reload };
}

export const clock = (sec: number) =>
  `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
export const gb = (n: number) => (n / 1e9).toFixed(0);
export function ago(iso: string): string {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "방금";
  if (s < 3600) return `${Math.floor(s / 60)}분 전`;
  if (s < 86400) return `${Math.floor(s / 3600)}시간 전`;
  return `${Math.floor(s / 86400)}일 전`;
}
