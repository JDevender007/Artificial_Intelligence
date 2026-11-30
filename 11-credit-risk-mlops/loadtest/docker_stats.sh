#!/usr/bin/env bash
# Run the credops image and record docker stats idle and under the CI Locust load (20 users, 10/s, 30 s).
# Usage: docker build -t credops . && bash loadtest/docker_stats.sh   (writes reports/docker/)
set -u
P="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$P/reports/docker"
mkdir -p "$OUT"
docker rm -f api >/dev/null 2>&1
docker run -d --name api -p 8000:8000 credops >/dev/null
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
curl -s http://127.0.0.1:8000/health; echo
sleep 5
FMT='{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}},{{.PIDs}}'
echo "phase,ts,name,cpu,mem_usage,mem_perc,pids" > "$OUT/stats.csv"
for i in 1 2 3; do echo "idle,$(date +%s),$(docker stats --no-stream --format "$FMT" api)" >> "$OUT/stats.csv"; done
( for i in $(seq 1 14); do echo "load,$(date +%s),$(docker stats --no-stream --format "$FMT" api)" >> "$OUT/stats.csv"; done ) &
SAMPLER=$!
cd "$P"
"${PYTHON:-.venv/Scripts/python.exe}" -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 10 -t 30s --csv reports/docker/locust --only-summary > reports/docker/locust_stdout.txt 2>&1
wait $SAMPLER
for i in 1 2; do echo "after,$(date +%s),$(docker stats --no-stream --format "$FMT" api)" >> "$OUT/stats.csv"; done
docker image inspect credops --format '{{.Size}}' > "$OUT/image_size_bytes.txt"
docker version --format 'docker {{.Server.Version}}' > "$OUT/env.txt"
docker info --format 'vm_mem_bytes {{.MemTotal}} cpus {{.NCPU}}' >> "$OUT/env.txt"
docker rm -f api >/dev/null
cat "$OUT/stats.csv"; cat "$OUT/image_size_bytes.txt" "$OUT/env.txt"; tail -15 "$OUT/locust_stdout.txt"
