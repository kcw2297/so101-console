"""RunPod REST API v2에서 쓰는 만큼만. https://docs.runpod.io/api-reference-v2"""

import httpx

BASE = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
MIN_MEMORY_GB = 16


class RunPodError(Exception):
    pass


class RunPod:
    def __init__(self, api_key: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(headers={"Authorization": f"Bearer {api_key}"}, timeout=30, transport=transport)

    async def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            r = await self._http.request(method, BASE + path, **kwargs)
        except httpx.HTTPError as e:
            raise RunPodError(f"RunPod에 연결하지 못했어요: {type(e).__name__}") from e
        if r.status_code >= 400:
            why = {401: "API 키가 맞지 않아요.", 402: "잔액이 부족해요.", 403: "API 키에 권한이 없어요."}
            raise RunPodError(f"RunPod: {why.get(r.status_code) or f'{r.status_code} {r.text[:300]}'}")
        return r.json() if r.content else {}

    async def gpus(self) -> list[dict]:
        """지금 빌릴 수 있는 GPU를 싼 순서로."""
        out = await self._call("GET", "/catalog/gpus",
                               params={"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE", "minCudaVersion": "12.8"})
        return sorted(({"id": g["id"], "name": g["name"], "memory": g["memory"], "price": g["price"]["secure"],
                        "availability": g["availability"]}
                       for g in out["gpus"]
                       if g["manufacturer"] == "NVIDIA" and g["secure"] and g["price"].get("secure")
                       and g["memory"] >= MIN_MEMORY_GB and g.get("availability", "NONE") != "NONE"),
                      key=lambda g: g["price"])

    async def create(self, name: str, gpu: str, script: list[str], env: dict[str, str], stop_at: str, key: str) -> dict:
        return await self._call("POST", "/pods", headers={"Idempotency-Key": key}, json={
            "name": name, "image": IMAGE, "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"}, "cloud": "SECURE",
            "disk": 40, "entrypoint": script[:1], "cmd": script[1:], "env": env,
            # 콘솔이 꺼져 있어도 비용이 계속 나가지 않게 하는 두 겹의 안전장치
            "restarts": {"policy": "NEVER", "terminateOnExit": True}, "stopAt": stop_at,
        })

    async def get(self, pod_id: str) -> dict | None:
        """서버의 지금 상태. 이미 지워졌으면 None."""
        try:
            r = await self._http.get(f"{BASE}/pods/{pod_id}")
        except httpx.HTTPError as e:
            raise RunPodError(f"RunPod에 연결하지 못했어요: {type(e).__name__}") from e
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            raise RunPodError(f"RunPod: {r.status_code}")
        return r.json()

    async def delete(self, pod_id: str) -> None:
        if await self.get(pod_id) is not None:
            await self._call("DELETE", f"/pods/{pod_id}")

    async def close(self) -> None:
        await self._http.aclose()
