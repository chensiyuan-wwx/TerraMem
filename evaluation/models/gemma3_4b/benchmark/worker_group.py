"""Disjoint history assignment and supervised resident subprocess workers."""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading
import time


def assign_histories(jobs, workers):
    if workers not in (1, 2):
        raise ValueError('This profile supports one or two workers')
    costs = {}
    for job in jobs:
        # Keep all methods/modes of a history together. Long memory ingestion
        # and question counts both contribute to this scheduling estimate.
        # Mem0 repeatedly processes accumulated memories. Quadratic turn cost
        # is a scheduling heuristic, not a wall-clock prediction.
        turns = job['turns']
        ingestion = turns * turns if job['method'] == 'mem0' else turns
        costs[job['history']] = costs.get(job['history'], 0) + ingestion + sum(map(len, job['qas'].values()))
    groups = [[] for _ in range(workers)]
    loads = [0] * workers
    for history in sorted(costs, key=lambda h: (-costs[h], h)):
        worker = min(range(workers), key=lambda i: (loads[i], i))
        groups[worker].append(history)
        loads[worker] += costs[history]
    return groups


def run_workers(commands, output, env=None):
    """Relay logs; on failure let the other worker finish its current method.

    Workers must check stop_requested before starting each method. A keyboard
    interruption terminates children; interrupted database writes stay dirty.
    """
    output = Path(output)
    stop = output / 'stop_requested'
    if stop.exists():
        stop.unlink()
    children, readers = [], []
    print_lock = threading.Lock()

    def relay(process, worker):
        with process.stdout, (output / 'workers' / str(worker) / 'console.log').open('a', encoding='utf-8') as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                with print_lock:
                    print(f'[W{worker}] {line.rstrip()}', flush=True)

    try:
        for worker, command in enumerate(commands):
            (output / 'workers' / str(worker)).mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', bufsize=1,
                                       env=env, stdin=subprocess.DEVNULL)
            children.append(process)
            reader = threading.Thread(target=relay, args=(process, worker), daemon=True)
            reader.start()
            readers.append(reader)
        noticed_failure = False
        while any(process.poll() is None for process in children):
            if not noticed_failure and any(p.poll() not in (None, 0) for p in children):
                stop.write_text('A worker failed; stop after the current method.', encoding='utf-8')
                print('A worker failed. The other worker will finish its current method and save its store before stopping.', flush=True)
                noticed_failure = True
            time.sleep(0.2)
        for reader in readers:
            reader.join()
        codes = [p.returncode for p in children]
        if any(codes):
            raise RuntimeError(f'Worker exit codes {codes}; inspect workers/*/console.log. No final merge published.')
        return codes
    except BaseException:
        for process in children:
            if process.poll() is None:
                process.terminate()
        for process in children:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for reader in readers:
            reader.join(timeout=2)
        raise
