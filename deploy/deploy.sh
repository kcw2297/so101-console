#!/usr/bin/env bash
# 커밋된 코드를 AWS에 올린다. 처음에는 만들고, 다음부터는 고친다.
#   CONSOLE_ACCESS_CODE=<12자 이상> deploy/deploy.sh
# 지우기: aws cloudformation delete-stack --stack-name so101-console
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-ap-northeast-2}" AWS_DEFAULT_REGION="${AWS_REGION:-ap-northeast-2}"
stack=so101-console

# 꺼진 서버에는 새 버전을 올릴 수 없다.
if aws cloudformation describe-stacks --stack-name "$stack" >/dev/null 2>&1; then deploy/power.sh start; fi

account=$(aws sts get-caller-identity --query Account --output text)
bucket=$(aws elasticbeanstalk create-storage-location --query S3Bucket --output text)
platform=$(aws elasticbeanstalk list-available-solution-stacks --output text \
  --query "SolutionStacks[?contains(@, 'Amazon Linux 2023') && ends_with(@, 'running Docker')] | [0]")
key="$stack/$(git rev-parse --short HEAD).zip"
bundle=$(mktemp -d)/app.zip
git archive --format=zip -o "$bundle" HEAD
aws s3 cp --only-show-errors "$bundle" "s3://$bucket/$key"

params=(Bucket="$bucket" Key="$key" SolutionStack="$platform" Cname="$stack-$(printf %s "$account" | sha256sum | cut -c1-8)")
# 코드를 주지 않으면 이미 정해 둔 것을 그대로 쓴다.
[[ -n "${CONSOLE_ACCESS_CODE:-}" ]] && params+=(AccessCode="$CONSOLE_ACCESS_CODE")
[[ -n "${CONSOLE_NOTICE:-}" ]] && params+=(Notice="$(python3 -c 'import sys, urllib.parse as u; print(u.quote(sys.argv[1]))' "$CONSOLE_NOTICE")")
# 도메인은 us-east-1에서 발급받은 인증서와 함께 준다.
[[ -n "${CONSOLE_DOMAIN:-}" ]] && params+=(Domain="$CONSOLE_DOMAIN" CertificateArn="${CONSOLE_CERTIFICATE:?인증서 ARN이 필요해요}")
aws cloudformation deploy --stack-name "$stack" --template-file deploy/template.yaml \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --parameter-overrides "${params[@]}"
aws cloudformation describe-stacks --stack-name "$stack" --query "Stacks[0].Outputs[?OutputKey=='Url'].OutputValue" --output text
