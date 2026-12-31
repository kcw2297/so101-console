#!/usr/bin/env bash
# 실제 로봇이 연결된 Jetson에 콘솔을 설치하거나 새 버전으로 바꾼다. Jetson 안에서, 관리자 권한 없이 실행한다.
#
#   deploy/jetson.sh            설치하고 켜기 (다시 실행하면 새 버전으로 바꾸고 다시 켠다)
#   deploy/jetson.sh key        RunPod API 키 넣기 (화면에 보이지 않게 입력받는다)
#
# 콘솔을 켜도 로봇의 힘은 들어오지 않는다. 화면에서 사람이 켜야 한다.
set -euo pipefail
cd "$(dirname "$0")/.."

LEROBOT="${LEROBOT_VENV:-$HOME/venvs/lerobot}"  # LeRobot과 PyTorch가 이미 설치된 가상환경
VENV="$HOME/venvs/so101-console"
CONF="$HOME/.config/so101-console/env"
UNIT="$HOME/.config/systemd/user/so101-console.service"
NODE="$HOME/.local/share/so101-console/node"

mkdir -p "$(dirname "$CONF")" "$(dirname "$UNIT")"
if [[ ! -f "$CONF" ]]; then
  (umask 077; cat > "$CONF" <<ENV
CONSOLE_ROBOT_DRIVER=real
CONSOLE_CAMERAS={"top":"/dev/cam_top","wrist":"/dev/cam_wrist"}
CONSOLE_DATA_DIR=$HOME/so101-console-data
CONSOLE_STATIC_DIR=$PWD/frontend/dist
CONSOLE_ACCESS_CODE=$(openssl rand -hex 8)
ENV
  )
fi

if [[ "${1:-}" == key ]]; then
  read -rsp "RunPod API 키: " key; echo
  [[ "$key" =~ ^[A-Za-z0-9_-]{20,}$ ]] || { echo "키 모양이 아니에요. 다시 복사해 주세요."; exit 1; }
  (umask 077; grep -v '^CONSOLE_RUNPOD_API_KEY=' "$CONF" > "$CONF.new" || true; echo "CONSOLE_RUNPOD_API_KEY=$key" >> "$CONF.new")
  mv "$CONF.new" "$CONF"
  systemctl --user restart so101-console
  echo "저장했어요. 콘솔을 다시 켰어요."
  exit
fi

# LeRobot 가상환경은 그대로 두고, 그 위에 콘솔에 필요한 것만 얹은 가상환경을 따로 만든다.
if [[ ! -x "$VENV/bin/python" ]]; then
  "$LEROBOT/bin/python" -m venv "$VENV"
  site=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  under=$("$LEROBOT/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  echo "import site; site.addsitedir('$under')" > "$site/lerobot.pth"
fi
"$VENV/bin/python" - <<'PY' > /tmp/so101-console-requirements.txt
import tomllib
print("\n".join(tomllib.load(open("backend/pyproject.toml", "rb"))["project"]["dependencies"]))
PY
"$VENV/bin/python" -m pip install -q -r /tmp/so101-console-requirements.txt
"$VENV/bin/python" -c 'import cv2, lerobot, torch; print("LeRobot", lerobot.__version__, "/ GPU", torch.cuda.is_available())'

if ! command -v node >/dev/null; then
  if [[ ! -x "$NODE/bin/node" ]]; then
    tmp=$(mktemp -d); base=https://nodejs.org/dist/latest-v22.x
    curl -fsSL "$base/SHASUMS256.txt" -o "$tmp/sums"
    file=$(grep -o "node-v22[0-9.]*-linux-$(uname -m | sed 's/aarch64/arm64/; s/x86_64/x64/').tar.xz" "$tmp/sums")
    curl -fsSL "$base/$file" -o "$tmp/$file"
    (cd "$tmp" && grep " $file\$" sums | sha256sum -c --quiet)
    mkdir -p "$NODE" && tar -xJf "$tmp/$file" -C "$NODE" --strip-components=1
    rm -r "$tmp"
  fi
  export PATH="$NODE/bin:$PATH"
fi
(cd frontend && npm ci --no-audit --no-fund --silent && npm run build --silent)

cat > "$UNIT" <<UNITFILE
[Unit]
Description=SO-101 Console
After=network-online.target

[Service]
WorkingDirectory=$PWD/backend
EnvironmentFile=$CONF
ExecStart=$VENV/bin/python -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 3
Restart=on-failure
RestartSec=5
# 끌 때 팔을 제자리에 내려놓을 시간을 준다
TimeoutStopSec=45

[Install]
WantedBy=default.target
UNITFILE
systemctl --user daemon-reload
systemctl --user enable -q so101-console
systemctl --user restart so101-console
loginctl enable-linger 2>/dev/null || echo "로그아웃해도 켜져 있게 하려면 한 번만 실행해 주세요: sudo loginctl enable-linger $USER"
for _ in $(seq 30); do curl -fsS localhost:8000/api/robot >/dev/null 2>&1 && break; sleep 1; done
curl -fsS localhost:8000/api/robot >/dev/null
echo "켜졌어요: http://$(hostname).local:8000  (접속 코드는 $CONF 안에 있어요)"
