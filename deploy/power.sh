#!/usr/bin/env bash
# 배포한 서버를 켜고 끈다: deploy/power.sh start|stop|status
# 매일 밤 12시(한국 시간)에는 저절로 꺼진다. 껐다 켜도 기록한 데이터는 남는다.
set -euo pipefail
action="${1:?start, stop, status 중 하나를 적어 주세요}"
export AWS_DEFAULT_REGION="${AWS_REGION:-ap-northeast-2}"
fn=$(aws cloudformation describe-stacks --stack-name so101-console \
  --query "Stacks[0].Outputs[?OutputKey=='PowerFunction'].OutputValue" --output text)
out=$(mktemp)
raw=() # AWS CLI 버전 2는 이 옵션이 있어야 JSON을 그대로 받는다
[[ "$(aws --version 2>&1)" == aws-cli/2* ]] && raw=(--cli-binary-format raw-in-base64-out)
error=$(aws lambda invoke --function-name "$fn" ${raw[@]+"${raw[@]}"} --cli-read-timeout 310 \
  --payload "{\"action\":\"$action\"}" --query FunctionError --output text "$out")
cat "$out"; echo
[[ "$error" == None ]]
