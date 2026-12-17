"""S7 - Test de resilience a une inondation (tourne sur eo-attacker, labo isole).

Ce n'est PAS un DDoS (pas de botnet, pas d'amplification, pas de cible externe) : c'est un test
de charge d'une seule source contre NOS propres serveurs du labo, pour mesurer si le service tient
debout et se degrade proprement sous une rafale de requetes. La vraie defense volumetrique (botnet)
se fait a la couche reseau (CDN, pare-feu, scrubbing), hors du prototype.

On lance N requetes GET concurrentes pendant une duree donnee et on mesure debit, latences
(p50/p95), erreurs. Un serveur sain reste joignable ; un serveur fragile s'ecroule (timeouts).

    python3 flood.py --url http://192.168.56.20:8000/ --workers 50 --seconds 20
"""
from __future__ import annotations

import argparse
import statistics
import threading
import time
import urllib.request

stop = False
lats: list[float] = []
codes: dict[str, int] = {}
count = 0
_lock = threading.Lock()


def _tally(key: str):
    codes[key] = codes.get(key, 0) + 1


def worker(url: str, timeout: float):
    global count
    while not stop:
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                r.read(2048)
            dt = (time.perf_counter() - t0) * 1000
            with _lock:
                lats.append(dt); count += 1; _tally("200")
        except urllib.error.HTTPError as e:          # 429 = throttled (rate limit working)
            with _lock:
                count += 1; _tally(str(e.code))
        except Exception:
            with _lock:
                count += 1; _tally("error")


def main():
    global stop
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--workers", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--timeout", type=float, default=5)
    a = ap.parse_args()

    threads = [threading.Thread(target=worker, args=(a.url, a.timeout), daemon=True) for _ in range(a.workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    time.sleep(a.seconds)
    stop = True
    time.sleep(min(a.timeout, 3))
    elapsed = time.perf_counter() - t0

    print(f"target {a.url}")
    print(f"workers {a.workers}  duration {elapsed:.1f}s")
    print(f"requests {count}  by status {dict(sorted(codes.items()))}")
    served = codes.get("200", 0); throttled = codes.get("429", 0)
    print(f"served(200) {served}  throttled(429) {throttled}  ({throttled / max(count,1):.0%} shed)")
    print(f"throughput {count / elapsed:.0f} req/s")
    if lats:
        s = sorted(lats)
        p50 = s[len(s) // 2]
        p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
        print(f"latency ms  p50 {p50:.0f}  p95 {p95:.0f}  max {max(s):.0f}  mean {statistics.mean(s):.0f}")


if __name__ == "__main__":
    main()
