import { Power as PowerIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useConsole } from "./App";
import { api } from "./api";

const MODE: Record<string, string> = {
  off: "힘 꺼짐", hold: "힘 켜짐", align: "리더암에 맞추는 중", signal: "곧 따라가요", follow: "리더암을 따라가는 중", return: "내려놓는 중",
};

/** 실제 로봇의 모터 힘을 켜고 끈다. 켜면 팔이 버티고, 그냥 끄면 떨어지므로 두 번 확인한다. */
export function Power() {
  const { robot, live, mine, run } = useConsole();
  const [asking, setAsking] = useState<"on" | "off" | null>(null);
  const [busy, setBusy] = useState(false);
  if (!robot.needs_power || !live) return null;
  const send = async (body: { on: boolean; now?: boolean }) => {
    setAsking(null);
    setBusy(true);
    await run(() => api("/robot/power", "POST", body));
    setBusy(false);
  };
  return (
    <>
      <span className={`power ${live.powered ? "on" : ""}`}><PowerIcon size={14} /> {MODE[live.arm.mode ?? "off"]}</span>
      {mine && !live.powered && <button disabled={busy || !!live.fault} onClick={() => setAsking("on")}>{busy ? "켜는 중" : "힘 켜기"}</button>}
      {mine && live.powered && <button disabled={busy} onClick={() => setAsking("off")}>힘 끄기</button>}
      {asking && <Confirm on={asking === "on"} canReturn={!live.fault} onClose={() => setAsking(null)} onSend={send} />}
    </>
  );
}

function Confirm({ on, canReturn, onClose, onSend }: {
  on: boolean; canReturn: boolean; onClose: () => void; onSend: (body: { on: boolean; now?: boolean }) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => ref.current?.showModal(), []);
  return (
    <dialog ref={ref} onClose={onClose}>
      <form onSubmit={(e) => { e.preventDefault(); onSend({ on }); }}>
        <h2>{on ? "로봇팔의 힘을 켤까요?" : "로봇팔의 힘을 끌까요?"}</h2>
        {on ? (
          <>
            <p className="muted">켜면 지금 자세로 버티고, 그 뒤로는 화면의 명령대로 움직여요. 끌 때는 지금 자세로 돌아와요.</p>
            <label className="check"><input type="checkbox" checked={ready} onChange={(e) => setReady(e.target.checked)} />팔 옆에 있고, 주변에 손과 케이블이 없어요</label>
            <div className="row end">
              <button type="button" onClick={onClose}>취소</button>
              <button className="primary" disabled={!ready}>힘 켜기</button>
            </div>
          </>
        ) : (
          <>
            <p className="muted">내려놓고 끄기는 힘을 켰던 자세로 천천히 돌아간 뒤에 꺼요. 바로 끄면 팔이 떨어지니 먼저 손으로 받쳐 주세요.</p>
            <label className="check"><input type="checkbox" checked={ready} onChange={(e) => setReady(e.target.checked)} />팔을 손으로 받치고 있어요</label>
            <div className="row end">
              <button type="button" onClick={onClose}>취소</button>
              <button type="button" className="danger" disabled={!ready} onClick={() => onSend({ on: false, now: true })}>바로 끄기</button>
              <button className="primary" disabled={!canReturn}>내려놓고 끄기</button>
            </div>
          </>
        )}
      </form>
    </dialog>
  );
}
