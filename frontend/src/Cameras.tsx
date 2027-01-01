import { useEffect, useRef, useState } from "react";
import { useConsole } from "./App";
import { accessCode } from "./api";

const LABEL: Record<string, string> = { top: "위 카메라", wrist: "손목 카메라" };

/** 화면 한 장을 다 받은 뒤에 다음 장을 부른다. 느린 연결에서는 저절로 뜸해져 로봇 쪽에 부담을 주지 않는다. */
function usePicture(path: string, everyMs: number | null) {
  const [picture, setPicture] = useState<{ url: string | null; error: string | null }>({ url: null, error: null });
  const wanted = useRef(path);
  const busy = useRef(false);
  const alive = useRef(true);
  const retryAt = useRef(0); // 코드가 없거나 연결이 끊겼을 때 쉬지 않고 다시 묻지 않게

  const load = useRef(async () => {
    if (busy.current) return;
    busy.current = true;
    const now = wanted.current;
    let next: typeof picture;
    try {
      const res = await fetch(`/api${now}`, { headers: { "X-Access-Code": encodeURIComponent(accessCode.get()) } });
      next = res.ok ? { url: URL.createObjectURL(await res.blob()), error: null }
        : { url: null, error: res.status === 403 ? "접속 코드를 넣으면 보여요" : "화면 없음" };
    } catch {
      next = { url: null, error: "연결 끊김" };
    }
    busy.current = false;
    retryAt.current = next.error ? Date.now() + 2000 : 0;
    if (!alive.current) return void (next.url && URL.revokeObjectURL(next.url));
    setPicture((old) => {
      if (old.url) URL.revokeObjectURL(old.url);
      return next;
    });
    if (wanted.current !== now) load.current();
  });

  useEffect(() => {
    wanted.current = path;
    load.current();
  }, [path]);
  useEffect(() => {
    if (!everyMs) return;
    const timer = setInterval(() => { if (!document.hidden && Date.now() >= retryAt.current) load.current(); }, everyMs);
    return () => clearInterval(timer);
  }, [everyMs]);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);
  return picture;
}

/** 녹화한 시연의 첫 장면. 지금 화면에 반투명하게 겹쳐, 물건을 시연 때와 같은 자리에 놓게 돕는다. */
function Guide({ episode, name }: { episode: number; name: string }) {
  const { url } = usePicture(`/episodes/${episode}/images/${name}/0`, null);
  return url && <img className="guide" src={url} alt="녹화한 시연의 첫 장면" />;
}

function Picture({ name, path, everyMs, guide }: { name: string; path: string; everyMs: number | null; guide?: number }) {
  const { url, error } = usePicture(path, everyMs);
  const label = LABEL[name] ?? name;
  return (
    <figure className="camera">
      {url ? <img src={url} alt={label} /> : <div>{error ?? "불러오는 중"}</div>}
      {url && guide !== undefined && <Guide episode={guide} name={name} />}
      <figcaption>{label}</figcaption>
    </figure>
  );
}

/** guide는 겹쳐 볼 에피소드. 주지 않으면 지금 화면만 보인다. */
export function LiveCameras({ guide }: { guide?: number }) {
  const { robot } = useConsole();
  const [on, setOn] = useState(false);
  if (!robot.cameras.length) return null;
  return (
    <>
      {guide !== undefined && (
        <label className="check">
          <input type="checkbox" checked={on} onChange={(e) => setOn(e.target.checked)} />
          시연 첫 장면 겹쳐 보기 <span className="muted">두 화면의 물건이 하나로 겹치게 놓으세요</span>
        </label>
      )}
      <div className="cameras">
        {robot.cameras.map((n) => <Picture key={n} name={n} path={`/cameras/${n}`} everyMs={100} guide={on ? guide : undefined} />)}
      </div>
    </>
  );
}

export function EpisodeCameras({ episode, names, index }: { episode: number; names: string[]; index: number }) {
  if (!names.length) return null;
  return <div className="cameras">{names.map((n) => <Picture key={n} name={n} path={`/episodes/${episode}/images/${n}/${index}`} everyMs={null} />)}</div>;
}
