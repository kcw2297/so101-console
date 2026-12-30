import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import URDFLoader, { type URDFRobot } from "urdf-loader";
import type { Pose } from "./api";

const VIEWS = {
  사선: [0.42, 0.34, 0.42],
  정면: [0.62, 0.16, 0],
  위: [0.12, 0.75, 0.001],
  옆: [0.12, 0.16, 0.62],
} as const;
type View = keyof typeof VIEWS;
const CENTER = new THREE.Vector3(0.14, 0.12, 0);

/** LeRobot의 그리퍼 0~100%를 URDF 관절 각도(-10°~100°)로 바꾼다. */
const toRad = (name: string, v: number) => THREE.MathUtils.degToRad(name === "gripper" ? -10 + v * 1.1 : v);

function paint(robot: THREE.Object3D, ghost: boolean) {
  robot.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    const motor = o.userData.motor as boolean;
    o.material = ghost
      ? new THREE.MeshBasicMaterial({ color: 0x5b9dff, transparent: true, opacity: 0.16, depthWrite: false })
      : new THREE.MeshStandardMaterial({ color: motor ? 0x24262b : 0x8a5be0, roughness: 0.55, metalness: motor ? 0.3 : 0.05 });
  });
}

type Props = { pose: Pose | null; ghost?: Pose | null; caption?: string; children?: React.ReactNode };

/** SO-101 3D 화면. pose는 실제 자세, ghost는 목표 자세(반투명). */
export function RobotView({ pose, ghost = null, caption, children }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef({ pose, ghost });
  latest.current = { pose, ghost };
  const setCamera = useRef<(v: View) => void>(() => {});
  const [view, setView] = useState<View>("사선");
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setStatus("error");
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x14161b);
    const grid = new THREE.GridHelper(1.6, 32, 0x3a4150, 0x23272f);
    scene.add(grid, new THREE.HemisphereLight(0xffffff, 0x33384a, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(1, 2, 1.5);
    scene.add(sun);
    const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 10);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.minDistance = 0.2;
    controls.maxDistance = 2;
    setCamera.current = (v) => {
      camera.position.fromArray(VIEWS[v]).add(new THREE.Vector3(0, 0.08, 0));
      controls.target.copy(CENTER);
      controls.update();
    };
    setCamera.current("사선");

    let robot: URDFRobot | null = null;
    let shadow: URDFRobot | null = null;
    let disposed = false;
    const manager = new THREE.LoadingManager();
    let failed = false;
    manager.onError = () => {
      failed = true;
      if (!disposed) setStatus("error");
    };
    manager.onLoad = () => {
      if (disposed || failed || !robot) return;
      robot.rotation.x = -Math.PI / 2; // URDF는 Z가 위, three.js는 Y가 위
      shadow = robot.clone() as URDFRobot;
      paint(robot, false);
      paint(shadow, true);
      shadow.visible = false;
      scene.add(robot, shadow);
      setStatus("ready");
    };
    const loader = new URDFLoader(manager);
    loader.loadMeshCb = (path, mgr, _material, done) => {
      new STLLoader(mgr).load(
        path,
        (geometry) => {
          const mesh = new THREE.Mesh(geometry);
          mesh.userData.motor = path.includes("sts3215");
          done(mesh);
        },
        undefined,
        (e) => done(null as unknown as THREE.Object3D, e as Error),
      );
    };
    loader.load("/so101/so101.urdf", (r) => (robot = r));

    const resize = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = el;
      if (!w || !h) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    });
    resize.observe(el);

    renderer.setAnimationLoop(() => {
      const { pose, ghost } = latest.current;
      if (robot && pose) for (const [n, v] of Object.entries(pose)) robot.setJointValue(n, toRad(n, v));
      if (shadow) {
        const away = !!ghost && !!pose && Object.keys(ghost).some((n) => Math.abs(ghost[n] - pose[n]) > 1.5);
        shadow.visible = away;
        if (away) for (const [n, v] of Object.entries(ghost!)) shadow.setJointValue(n, toRad(n, v));
      }
      controls.update();
      renderer.render(scene, camera);
    });
    return () => {
      disposed = true;
      renderer.setAnimationLoop(null);
      resize.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          (o.material as THREE.Material).dispose();
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  return (
    <div className="viewer">
      <div className="viewer-canvas" ref={host} role="img" aria-label="SO-101 로봇 3D 화면" />
      <div className="viewer-caption">
        SO-101 · 관절 6{caption && <><br />{caption}</>}
      </div>
      {status !== "ready" && (
        <div className="viewer-status" role="status">
          {status === "loading" ? "로봇을 불러오는 중이에요" : "3D 화면을 표시하지 못했어요. 새로고침해 주세요."}
        </div>
      )}
      <div className="viewer-views" role="group" aria-label="보는 방향">
        {(Object.keys(VIEWS) as View[]).map((v) => (
          <button key={v} aria-pressed={v === view} onClick={() => { setView(v); setCamera.current(v); }}>{v}</button>
        ))}
      </div>
      {children}
    </div>
  );
}
