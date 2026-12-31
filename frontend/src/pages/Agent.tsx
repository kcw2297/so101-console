import {
  addEdge, Background, Controls, type Edge, Handle, type Node, type NodeProps, Position, ReactFlow, useEdgesState, useNodesState,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Bot, Braces, CircleCheck, CirclePlay, Grab, GitFork, Hourglass, Move3d, Pause, Play, Save, Timer, Trash2 } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { useConsole } from "../App";
import { api, type Job, type RobotInfo, type RunRecord, type SavedPose, useFetch } from "../api";
import { RobotView } from "../RobotView";
import { RunHistory } from "../RunHistory";

type Data = { type: Kind } & Record<string, unknown>;
type Graph = { blocks: { id: string; x: number; y: number; data: Data }[]; edges: { source: string; exit: string; target: string }[] };
type Problem = { block: string | null; message: string };
type Plan = { id: number; name: string; version: number; graph: Graph; problems: Problem[] };
type BlockNode = Node<Data, "block">;

const KINDS = {
  start: { label: "시작", icon: CirclePlay, exits: ["out"], init: { repeat: 1 } },
  pose: { label: "포즈로 이동", icon: Move3d, exits: ["out"], init: { pose_id: null } },
  policy: { label: "모델 실행", icon: Bot, exits: ["out"], init: { job_id: null, step: null, seconds: 10 } },
  gripper: { label: "그리퍼", icon: Grab, exits: ["out"], init: { value: 0 } },
  wait: { label: "기다리기", icon: Timer, exits: ["out"], init: { seconds: 1 } },
  until: { label: "조건까지 기다리기", icon: Hourglass, exits: ["met", "timeout"], init: { expr: "", seconds: 10 } },
  condition: { label: "조건", icon: GitFork, exits: ["true", "false"], init: { expr: "" } },
  set: { label: "변수 설정", icon: Braces, exits: ["out"], init: { name: "", expr: "" } },
  end: { label: "끝", icon: CircleCheck, exits: [], init: { result: "success" } },
} as const;
type Kind = keyof typeof KINDS;
const EXIT: Record<string, string> = { out: "", true: "참", false: "거짓", met: "만족", timeout: "시간 초과" };

type Look = { poses: SavedPose[]; jobs: Job[]; current: string | null; bad: Set<string> };
const LookContext = createContext<Look>({ poses: [], jobs: [], current: null, bad: new Set() });

function summary(d: Data, { poses, jobs }: Look): string {
  switch (d.type) {
    case "start": return `${d.repeat}회 반복`;
    case "pose": return poses.find((p) => p.id === d.pose_id)?.name ?? "포즈를 골라 주세요";
    case "policy": {
      const job = jobs.find((j) => j.id === d.job_id);
      return job ? `${job.name} · ${d.seconds}초` : "모델을 골라 주세요";
    }
    case "gripper": return `${d.value}%`;
    case "wait": return `${d.seconds}초`;
    case "until": return `${d.expr || "식을 적어 주세요"} · 최대 ${d.seconds}초`;
    case "condition": return String(d.expr || "식을 적어 주세요");
    case "set": return d.name ? `${d.name} = ${d.expr}` : "변수를 적어 주세요";
    case "end": return d.result === "fail" ? "실패로 끝냄" : "성공으로 끝냄";
  }
}

function BlockView({ id, data, selected }: NodeProps<BlockNode>) {
  const look = useContext(LookContext);
  const kind = KINDS[data.type];
  const state = look.current === id ? "running" : look.bad.has(id) ? "bad" : "";
  return (
    <div className={`block ${state}`} data-selected={selected || undefined}>
      {data.type !== "start" && <Handle type="target" position={Position.Left} />}
      <b><kind.icon size={14} />{kind.label}</b>
      <small>{summary(data, look)}</small>
      {kind.exits.map((x, i) => (
        <Handle key={x} id={x} type="source" position={Position.Right} style={{ top: `${((i + 1) / (kind.exits.length + 1)) * 100}%` }}>
          {EXIT[x] && <span className="exit">{EXIT[x]}</span>}
        </Handle>
      ))}
    </div>
  );
}
const nodeTypes = { block: BlockView };

const toNodes = (g: Graph): BlockNode[] => g.blocks.map((b) => ({ id: b.id, type: "block", position: { x: b.x, y: b.y }, data: b.data, deletable: b.data.type !== "start" }));
const toEdges = (g: Graph): Edge[] => g.edges.map((e) => ({ id: `${e.source}-${e.exit}`, source: e.source, sourceHandle: e.exit, target: e.target }));
const toGraph = (nodes: BlockNode[], edges: Edge[]): Graph => ({
  blocks: nodes.map((n) => ({ id: n.id, x: Math.round(n.position.x), y: Math.round(n.position.y), data: n.data })),
  edges: edges.map((e) => ({ source: e.source, exit: e.sourceHandle ?? "out", target: e.target })),
});
const EMPTY: Graph = {
  blocks: [{ id: "start", x: 0, y: 100, data: { type: "start", repeat: 1 } }, { id: "end", x: 520, y: 100, data: { type: "end", result: "success" } }],
  edges: [],
};

export function Agent() {
  const { run } = useConsole();
  const { data: plans, reload } = useFetch<{ id: number; name: string; blocks: number }[]>("/plans");
  const [picked, setPicked] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const id = plans?.find((p) => p.id === picked)?.id ?? plans?.[0]?.id ?? null;
  const { data: plan, error, reload: reloadPlan } = useFetch<Plan>(id === null ? null : `/plans/${id}`);

  const leave = () => !dirty || window.confirm("저장하지 않은 변경이 있어요. 버리고 옮길까요?");
  const create = async () => {
    if (!leave()) return;
    const names = new Set(plans?.map((p) => p.name));
    let n = 1;
    while (names.has(`새 계획 ${n}`)) n++;
    let made = 0;
    if (await run(async () => { made = (await api<Plan>("/plans", "POST", { name: `새 계획 ${n}`, graph: EMPTY })).id; })) {
      setPicked(made);
      reload();
    }
  };
  if (!plans) return <p className="muted">불러오는 중이에요</p>;
  return (
    <div className="stack">
      <div className="row">
        <select aria-label="계획 고르기" value={id ?? ""} disabled={!plans.length} onChange={(e) => leave() && setPicked(Number(e.target.value))}>
          {plans.length === 0 && <option value="">계획이 없어요</option>}
          {plans.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        <button onClick={create}>새 계획</button>
      </div>
      {error && <p role="alert">{error}</p>}
      {plan
        ? <Editor key={`${plan.id}:${plan.version}`} plan={plan} onDirty={setDirty} onSaved={() => { reload(); reloadPlan(); }} onDeleted={() => { setPicked(null); reload(); }} />
        : !plans.length && <div className="card empty"><h2>아직 계획이 없어요</h2><p className="muted">블록을 이어 로봇이 할 일의 순서를 만들 수 있어요.</p></div>}
    </div>
  );
}

function Editor({ plan, onDirty, onSaved, onDeleted }: { plan: Plan; onDirty: (d: boolean) => void; onSaved: () => void; onDeleted: () => void }) {
  const { robot, live, mine, run, claim } = useConsole();
  const { data: poses } = useFetch<SavedPose[]>("/poses");
  const { data: jobs } = useFetch<Job[]>("/training");
  const { data: runs, reload: reloadRuns } = useFetch<RunRecord[]>(`/runs?kind=plan&plan_id=${plan.id}`, 3000);
  const [nodes, setNodes, onNodesChange] = useNodesState<BlockNode>(toNodes(plan.graph));
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(toEdges(plan.graph));
  const [name, setName] = useState(plan.name);
  const [problems, setProblems] = useState(plan.problems);
  useEffect(() => setProblems(plan.problems), [plan]);

  const dirty = useMemo(() => {
    const same = (a: Graph, b: Graph) => JSON.stringify(a) === JSON.stringify(b);
    return name !== plan.name || !same(toGraph(nodes, edges), toGraph(toNodes(plan.graph), toEdges(plan.graph)));
  }, [name, nodes, edges, plan]);
  useEffect(() => { onDirty(dirty); return () => onDirty(false); }, [dirty, onDirty]);

  const task = live?.task?.plan_id === plan.id ? live.task : null;
  const locked = !!task;
  useEffect(() => { if (!locked) reloadRuns(); }, [locked, reloadRuns]);
  const chosen = nodes.find((n) => n.selected) ?? null;
  const look = useMemo<Look>(() => ({
    poses: poses ?? [], jobs: jobs ?? [], current: task?.block ?? null,
    bad: new Set(dirty ? [] : problems.flatMap((p) => p.block ?? [])),
  }), [poses, jobs, task?.block, problems, dirty]);

  const add = (type: Kind) => {
    let n = 1;
    while (nodes.some((x) => x.id === `${type}${n}`)) n++;
    const base = chosen ?? nodes[0];
    // 고른 블록 오른쪽에, 이미 있는 블록과 겹치지 않는 자리에 놓는다.
    const position = { x: (base?.position.x ?? 0) + 220, y: base?.position.y ?? 0 };
    while (nodes.some((x) => Math.abs(x.position.x - position.x) < 180 && Math.abs(x.position.y - position.y) < 80)) position.y += 100;
    setNodes([...nodes.map((x) => ({ ...x, selected: false })), { id: `${type}${n}`, type: "block", position, data: { type, ...KINDS[type].init }, selected: true }]);
  };
  const edit = useCallback((patch: Record<string, unknown>) => {
    setNodes((all) => all.map((n) => (n.selected ? { ...n, data: { ...n.data, ...patch } } : n)));
  }, [setNodes]);
  const remove = () => {
    if (!chosen) return;
    setNodes(nodes.filter((n) => n.id !== chosen.id));
    setEdges(edges.filter((e) => e.source !== chosen.id && e.target !== chosen.id));
  };

  const save = () => run(() => api("/plans/" + plan.id, "PUT", { name: name.trim(), graph: toGraph(nodes, edges), version: plan.version })).then((ok) => ok && onSaved());
  const blocked = !live ? "로봇과 연결이 끊겼어요."
    : live.task ? `'${live.task.title}' 실행 중이에요.`
    : dirty ? "저장하면 실행할 수 있어요."
    : problems.length ? "아래 고칠 곳을 고치면 실행할 수 있어요."
    : !mine ? "제어를 시작하면 실행할 수 있어요."
    : live.recording ? "기록을 저장하거나 버린 뒤에 실행할 수 있어요."
    : live.teleop ? "텔레오퍼레이션을 끄면 실행할 수 있어요." : !live.powered ? "위에서 로봇팔의 힘을 켜면 움직일 수 있어요." : null;

  return (
    <>
      <section className="card">
        <div className="row">
          <input className="plan-name" aria-label="계획 이름" maxLength={80} value={name} disabled={locked} onChange={(e) => setName(e.target.value)} />
          <button disabled={locked || !dirty || !name.trim()} onClick={save}><Save size={15} /> {dirty ? "저장" : "저장됨"}</button>
          {task ? (
            <>
              <button disabled={!mine} onClick={() => run(() => api("/task/pause", "POST", { on: !task.paused }))}>
                {task.paused ? <><Play size={15} /> 이어서 실행</> : <><Pause size={15} /> 일시정지</>}
              </button>
              <button className="danger" onClick={() => run(() => api("/robot/stop", "POST"))}>실행 멈추기</button>
            </>
          ) : live && !live.owner && !dirty && !problems.length ? (
            <button className="primary" onClick={claim}>제어 시작</button>
          ) : (
            <button className="primary" disabled={!!blocked} onClick={() => run(() => api(`/plans/${plan.id}/run`, "POST"))}><Play size={15} /> 실행</button>
          )}
          <button className="icon" aria-label="계획 삭제" disabled={locked} onClick={async () => {
            if (window.confirm(`'${plan.name}' 계획을 삭제할까요? 되돌릴 수 없어요.`) && await run(() => api(`/plans/${plan.id}`, "DELETE"))) onDeleted();
          }}><Trash2 size={15} /></button>
          <span className="muted grow" role="status">
            {task
              ? `${task.round}/${task.repeat}회 · ${task.elapsed.toFixed(0)}초 · ${task.waiting ? "일시정지" : task.paused ? "이 블록이 끝나면 멈춰요" : "실행 중에는 고칠 수 없어요"}`
              : blocked}
          </span>
        </div>
        <div className="palette" role="group" aria-label="블록 추가">
          {(Object.keys(KINDS) as Kind[]).filter((k) => k !== "start").map((k) => {
            const { icon: Icon, label } = KINDS[k];
            return <button key={k} disabled={locked} onClick={() => add(k)}><Icon size={14} /> {label}</button>;
          })}
        </div>
      </section>
      <div className="grid agent">
        <div className="flow">
          <LookContext.Provider value={look}>
            <ReactFlow
              nodes={nodes} edges={edges} nodeTypes={nodeTypes} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
              onConnect={(c) => setEdges((all) => addEdge(
                { ...c, id: `${c.source}-${c.sourceHandle}` },
                all.filter((e) => !(e.source === c.source && e.sourceHandle === c.sourceHandle)), // 한 출구에는 선 하나
              ))}
              isValidConnection={(c) => c.source !== c.target}
              nodesDraggable={!locked} nodesConnectable={!locked} deleteKeyCode={locked ? null : ["Backspace", "Delete"]}
              fitView fitViewOptions={{ padding: 0.15, maxZoom: 1 }} minZoom={0.3}
            >
              <Background gap={20} />
              <Controls showInteractive={false} />
            </ReactFlow>
          </LookContext.Provider>
        </div>
        <div className="stack">
          <RobotView pose={live?.position ?? null} caption="실시간" />
          {task && Object.keys(task.variables ?? {}).length > 0 && (
            <section className="card">
              <h2>변수</h2>
              <dl className="checks">{Object.entries(task.variables!).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{String(v)}</dd></div>)}</dl>
            </section>
          )}
          {!locked && (chosen
            ? <Settings key={chosen.id} data={chosen.data} look={look} robot={robot} edit={edit} remove={remove} />
            : <section className="card"><p className="muted">블록을 누르면 설정이 나타나요. 블록 오른쪽 점을 끌어 다음 블록에 이으면 순서가 생겨요. 선은 누르고 Backspace로 지워요.</p></section>)}
          {!dirty && problems.length > 0 && (
            <section className="card">
              <h2 className="BAD">고칠 곳 {problems.length}</h2>
              <ul className="pick">
                {problems.map((p, i) => (
                  <li key={i}><button onClick={() => p.block && setNodes(nodes.map((n) => ({ ...n, selected: n.id === p.block })))}>
                    <small>{p.block ? KINDS[nodes.find((n) => n.id === p.block)?.data.type ?? "start"].label + ": " : ""}{p.message}</small>
                  </button></li>
                ))}
              </ul>
            </section>
          )}
          <section className="card">
            <h2>실행 기록</h2>
            <RunHistory runs={runs} empty="실행하면 지나간 블록과 결과가 여기에 남아요." />
          </section>
        </div>
      </div>
    </>
  );
}

function Settings({ data, look, robot, edit, remove }: { data: Data; look: Look; robot: RobotInfo; edit: (p: Record<string, unknown>) => void; remove: () => void }) {
  const number = (key: string, label: string, min: number, max: number, step = 1) => (
    <label>{label}<input type="number" min={min} max={max} step={step} value={String(data[key])}
      onChange={(e) => edit({ [key]: Math.max(min, Math.min(max, Number(e.target.value))) })} /></label>
  );
  const expr = (label: string, example: string) => (
    <>
      <label>{label}<input className="code" spellCheck={false} maxLength={200} placeholder={example} value={String(data.expr)} onChange={(e) => edit({ expr: e.target.value })} /></label>
      <details>
        <summary>쓸 수 있는 이름</summary>
        <p className="muted">{robot.joints.map((j) => `${j.name} (${j.label})`).join(", ")}, round (몇 번째 반복인지), 변수 설정으로 만든 변수</p>
        <p className="muted">연산: + - * / % &lt; &gt; == != and or not abs min max</p>
      </details>
    </>
  );
  return (
    <section className="card">
      <div className="row between">
        <h2>{KINDS[data.type].label}</h2>
        {data.type !== "start" && <button onClick={remove}>블록 삭제</button>}
      </div>
      {data.type === "start" && number("repeat", "반복 횟수", 1, 100)}
      {data.type === "pose" && (
        <label>포즈
          <select value={String(data.pose_id ?? "")} onChange={(e) => edit({ pose_id: Number(e.target.value) || null })}>
            <option value="">고르기</option>
            {look.poses.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </label>
      )}
      {data.type === "policy" && (
        <>
          <label>모델
            <select value={data.job_id ? `${data.job_id}:${data.step}` : ""} onChange={(e) => {
              const [job_id, step] = e.target.value.split(":").map(Number);
              edit({ job_id: job_id || null, step: step || null });
            }}>
              <option value="">고르기</option>
              {look.jobs.flatMap((j) => [...j.checkpoints].reverse().map((s) => <option key={`${j.id}:${s}`} value={`${j.id}:${s}`}>{j.name} · {s} step</option>))}
            </select>
          </label>
          {number("seconds", "실행 시간 (초)", 0.1, 600, 0.1)}
        </>
      )}
      {data.type === "gripper" && number("value", "열림 정도 (0은 닫힘, 100은 열림)", 0, 100)}
      {data.type === "wait" && number("seconds", "시간 (초)", 0.1, 600, 0.1)}
      {data.type === "until" && <>{expr("이 식이 참이 될 때까지", "gripper < 20")}{number("seconds", "최대 시간 (초)", 0.1, 600, 0.1)}</>}
      {data.type === "condition" && expr("식", "gripper > 50 and round < 3")}
      {data.type === "set" && (
        <>
          <label>변수 이름<input className="code" maxLength={30} placeholder="tries" value={String(data.name)} onChange={(e) => edit({ name: e.target.value })} /></label>
          {expr("값", "round * 2")}
        </>
      )}
      {data.type === "end" && (
        <label>결과
          <select value={String(data.result)} onChange={(e) => edit({ result: e.target.value })}><option value="success">성공</option><option value="fail">실패</option></select>
        </label>
      )}
    </section>
  );
}
