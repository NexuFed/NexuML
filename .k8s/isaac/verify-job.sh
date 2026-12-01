#!/usr/bin/env bash
# Qualify only the internal registry artifacts; leave the deployed workstation alone.
set -euo pipefail
[[ ${1:-} =~ ^harbor\.ika\.rub\.de/library/nexuml-isaac@sha256:[0-9a-f]{64}$ ]]
[[ ${2:-} =~ ^harbor\.ika\.rub\.de/library/nexuml-isaac-verify@sha256:[0-9a-f]{64}$ ]]
k=(kubectl -n rglitza)
"${k[@]}" get networkpolicy isaac-workstation-private -o json | python3 -c '
import json, sys
s = json.load(sys.stdin)["spec"]
if (s["podSelector"] != {"matchLabels":{"app.kubernetes.io/name":"isaac-workstation"}} or
        "Ingress" not in s["policyTypes"] or s.get("ingress")):
    sys.exit("Expected the private workstation deny-ingress policy")
'
manifest=$(sed -e "s|image: ISAAC_IMAGE|image: $1|" -e "s|image: DECODER_IMAGE|image: $2|" \
  "$(dirname "$0")/verify-job.yaml")
"${k[@]}" create --dry-run=server -f - <<<"$manifest" >/dev/null
job=$("${k[@]}" create -f - -o name <<<"$manifest")
echo "Checking $job"
cleanup() {
  for c in train editor decode; do
    "${k[@]}" logs "$job" -c "$c" --tail=12 >&2 || true
  done
  "${k[@]}" delete "$job" --wait=false >&2 || true
}
trap cleanup EXIT
# Kubernetes 1.32 emits SuccessCriteriaMet/FailureTarget before final pod cleanup.
"${k[@]}" wait "$job" --for='jsonpath={.status.conditions}' --timeout=42m
case $("${k[@]}" get "$job" -o 'jsonpath={.status.conditions[0].type}') in
  Complete|SuccessCriteriaMet) ;;
  *) exit 1 ;;
esac
"${k[@]}" wait "$job" --for=condition=Complete --timeout=2m
"${k[@]}" logs "$job" -c train | grep '^NEXUML_GPU '
"${k[@]}" logs "$job" -c decode | grep -F 'Decoded Isaac editor'
