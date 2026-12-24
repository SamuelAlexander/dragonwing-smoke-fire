#!/bin/bash
# Run the D-Fire training on a rented RunPod GPU from this computer, with a spending cap.
#
#   scripts/cloud/launch_pod.sh up          # create an RTX 4090 community pod, wait for SSH
#   scripts/cloud/launch_pod.sh start       # copy scripts/ and vendor/YOLOX, start pod_train.sh
#   scripts/cloud/launch_pod.sh status      # last log lines, hours so far, cost so far
#   scripts/cloud/launch_pod.sh watchdog    # delete the pod when the cost cap is reached
#   scripts/cloud/launch_pod.sh pull        # copy logs, eval and best.pth back
#   scripts/cloud/launch_pod.sh down        # delete the pod (billing stops) and confirm
#
# Needs runpodctl with an API key (runpodctl doctor). The pod id and start time are kept in
# runs/pod.json. TRAIN_ARGS (default "s 640 60") and CAP_USD (default 8) can be overridden.
set -euo pipefail
cd "$(dirname "$0")/../.."
STATE=runs/pod.json
KEY=~/.runpod/ssh/runpodctl-ssh-key
# cloud:gpu offers tried in order (cheapest time per epoch first)
OFFERS=${OFFERS:-COMMUNITY:NVIDIA GeForce RTX 4090,COMMUNITY:NVIDIA GeForce RTX 3090,SECURE:NVIDIA GeForce RTX 4090}
IMAGE=${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}
TRAIN_ARGS=${TRAIN_ARGS:-s 640 60}
CAP_USD=${CAP_USD:-8}
REMOTE=/workspace/dragonwing-smoke-fire
RUN=runs/$(echo "$TRAIN_ARGS" | awk '{print $1 $2}')
mkdir -p runs

field() { /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$STATE" "$1"; }
pod_id() { field id; }

# ssh target: the "ssh" field of `pod get` (filled as soon as the container is up; `runpodctl
# ssh info` can lag), else the public IP and the host port mapped to 22
ssh_args() {
  runpodctl pod get "$(pod_id)" -o json | /usr/bin/python3 -c '
import json, re, sys
p = json.load(sys.stdin)
ip = port = None
f = p.get("ssh")
if isinstance(f, dict):
    ip = f.get("ip") or f.get("host") or f.get("publicIp")
    port = f.get("port") or f.get("publicPort")
    f = f.get("command") or f.get("cmd") or ""
if isinstance(f, str) and not (ip and port):
    m_ip, m_port = re.search(r"@([\d.]+)", f), re.search(r"-p\s*(\d+)", f)
    if m_ip and m_port:
        ip, port = m_ip.group(1), m_port.group(1)
if not (ip and port):
    ip = p.get("publicIp") or (p.get("runtime") or {}).get("publicIp")
    pm = p.get("portMappings") or {}
    port = pm.get("22") or pm.get(22)
if not (ip and port):
    sys.exit("no public SSH port yet: " + json.dumps({k: p.get(k) for k in ("desiredStatus", "ssh", "publicIp", "portMappings")}))
print(f"-p {port} root@{ip}")'
}
pssh() { # shellcheck disable=SC2046
  ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 $(ssh_args) "$@"; }

cost_so_far() {
  /usr/bin/python3 - "$STATE" <<'EOF'
import json, sys, time
s = json.load(open(sys.argv[1]))
h = (time.time() - s["created"]) / 3600
print(f"{h:.2f} h at ${s['usd_per_hr']}/h = ${h * s['usd_per_hr']:.2f} so far")
EOF
}

case ${1:-} in
up)
  [ -f "$STATE" ] && { echo "a pod is already recorded in $STATE; run down first"; exit 1; }
  # Community 4090s often report stock yet have no instance; then a community 3090, then secure.
  IFS=, read -r -a offers <<< "$OFFERS"
  for offer in "${offers[@]}"; do
    cloud=${offer%%:*}; GPU=${offer#*:}
    echo "creating a $cloud $GPU pod ($IMAGE)"
    t0=$(date +%s); wait_for=15m; [ "$cloud" = COMMUNITY ] && wait_for=5m
    if runpodctl pod create --name smoke-fire-train --gpu-id "$GPU" --cloud-type "$cloud" \
         --image "$IMAGE" --container-disk-in-gb 50 --ports '22/tcp' --min-cuda-version 12.8 \
         --wait --wait-timeout "$wait_for" -o json > runs/pod_create.json 2> runs/pod_create.err; then
      /usr/bin/python3 - "$cloud" "$t0" "$GPU" <<'EOF'
import json, sys
p = json.load(open("runs/pod_create.json"))
listed = {("COMMUNITY", "NVIDIA GeForce RTX 4090"): 0.34, ("COMMUNITY", "NVIDIA GeForce RTX 3090"): 0.22,
          ("SECURE", "NVIDIA GeForce RTX 4090"): 0.89}   # runpodctl gpu list, 2026-12-10
rate = p.get("costPerHr") or p.get("adjustedCostPerHr") or listed.get((sys.argv[1], sys.argv[3]), 0.89)
json.dump({"id": p["id"], "cloud": sys.argv[1], "gpu": sys.argv[3], "created": float(sys.argv[2]),
           "usd_per_hr": float(rate)},
          open("runs/pod.json", "w"), indent=1)
print(f"pod {p['id']} ({sys.argv[1]} {sys.argv[3]}) up at ${rate}/h")
EOF
      exit 0
    fi
    cat runs/pod_create.err
    # a create that timed out keeps its pod (and bills it): delete any pod of ours, by name
    runpodctl pod list -o json | /usr/bin/python3 -c '
import json, sys
print("\n".join(p["id"] for p in json.load(sys.stdin) if p.get("name") == "smoke-fire-train"))' \
      | while read -r id; do
          if [ -n "$id" ]; then runpodctl pod delete "$id" && echo "deleted leftover pod $id"; fi
        done || true
  done
  echo "no pod available from: $OFFERS"; exit 1
  ;;
start)
  echo "copying scripts/ and vendor/YOLOX to the pod"
  # shellcheck disable=SC2046
  COPYFILE_DISABLE=1 tar czf - --exclude __pycache__ --exclude .git scripts vendor/YOLOX \
    | pssh "mkdir -p $REMOTE && tar xzf - -C $REMOTE"
  pssh "cd $REMOTE && setsid nohup bash scripts/cloud/pod_train.sh $TRAIN_ARGS > pod_train.log 2>&1 < /dev/null & echo started"
  ;;
status)
  cost_so_far
  pssh "cd $REMOTE && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
        grep -E 'epoch .* done|val epoch|new best|timing' $RUN/train.log 2>/dev/null | tail -5; tail -3 pod_train.log"
  ;;
watchdog)
  # Deletes the pod once the cost reaches CAP_USD less 30 minutes of margin. Run it in the background.
  while [ -f "$STATE" ]; do
    runpodctl pod get "$(pod_id)" -o json 2>/dev/null | /usr/bin/python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
try:
    r = json.load(sys.stdin).get("costPerHr")
except ValueError:
    r = None
if r and float(r) != s["usd_per_hr"]:
    s["usd_per_hr"] = float(r); json.dump(s, open(sys.argv[1], "w"), indent=1)' "$STATE" || true
    over=$(/usr/bin/python3 -c 'import json,sys,time; s=json.load(open(sys.argv[1])); cap=float(sys.argv[2]); r=s["usd_per_hr"]; print(int((time.time()-s["created"])/3600*r + 0.5*r >= cap))' "$STATE" "$CAP_USD")
    if [ "$over" = 1 ]; then echo "cap \$$CAP_USD reached: deleting the pod"; "$0" pull || true; "$0" down; exit 0; fi
    sleep 120
  done
  ;;
pull)
  mkdir -p results/train/cloud ~/Datasets/smoke-fire-models runs/pulled
  pssh "cd $REMOTE && tar cf - --ignore-failed-read pod_train.log $RUN/train.log $RUN/eval_test.json $RUN/best.pth" \
    | tar xf - -C runs/pulled
  cp runs/pulled/pod_train.log runs/pulled/$RUN/train.log results/train/cloud/
  [ -f runs/pulled/$RUN/eval_test.json ] && cp runs/pulled/$RUN/eval_test.json results/train/cloud/
  if [ -f runs/pulled/$RUN/best.pth ]; then   # Steps 3 and 4 read $RUN/best.pth
    mkdir -p $RUN && cp runs/pulled/$RUN/best.pth $RUN/ && cp runs/pulled/$RUN/best.pth ~/Datasets/smoke-fire-models/
    ls -l $RUN/best.pth
  fi
  ;;
down)
  id=$(pod_id); cost_so_far
  runpodctl pod delete "$id"
  sleep 5
  if runpodctl pod list -o json | grep -q "\"$id\""; then echo "pod $id still listed"; exit 1; fi
  /usr/bin/python3 - "$STATE" "runs/pod_$id.json" <<'EOF2'
import json, sys, time
s = json.load(open(sys.argv[1])); s["deleted"] = time.time()
s["hours"] = round((s["deleted"] - s["created"]) / 3600, 3); s["usd_estimate"] = round(s["hours"] * s["usd_per_hr"], 2)
json.dump(s, open(sys.argv[2], "w"), indent=1); print(f"pod deleted after {s['hours']} h, about ${s['usd_estimate']}")
EOF2
  rm "$STATE"
  ;;
*) sed -n 2,13p "$0"; exit 2 ;;
esac
