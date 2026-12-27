#!/usr/bin/env bash
set -euo pipefail
if (( $# == 0 )); then set -- cost4 cost2 varied; fi
for setting in "$@"; do
    case "$setting" in
        cost4) args=(--injury-cost 4) ;;
        cost2) args=(--injury-cost 2) ;;
        varied) args=(--injury-cost 4 --varied-speed) ;;
        *) echo "Unknown setting $setting" >&2; exit 1 ;;
    esac
    dir="runs/$setting"
    mkdir -p "$dir"
    for seed in {1..5}; do
        python -u -m alife.train --seed "$seed" "${args[@]}" --out "$dir/seed$seed.json" | tee "$dir/seed$seed.log"
    done
    python -m alife.evaluate "$dir"/seed*.json > "$dir/evaluation.json"
done
