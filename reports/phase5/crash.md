# Phase 5: crash tests

1000 random SIGKILLs on one store that lived through all of them (seed 0, synchronous=FULL); 216043 operations acked along the way. After every kill the store was reopened (recovery ran) and checked.

Machine: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, 2 CPUs; 15 minutes.

**Rounds with any problem: 0 of 1000.**

## Where the random kills landed

The last named point the child had reached when the signal arrived.

| Last point reached | Kills |
| --- | --- |
| `store.put.written` | 199 |
| `store.put.begin` | 172 |
| `store.put.committed` | 133 |
| `engine.erase.saved` | 105 |
| `recover.replayed` | 72 |
| `(before the first point)` | 58 |
| `store.forget.committed` | 49 |
| `store.forget.written` | 47 |
| `worker.applied` | 47 |
| `index.save.replaced` | 28 |
| `store.prune.written` | 24 |
| `store.forget.begin` | 23 |
| `store.prune.committed` | 22 |
| `index.save.tmp_written` | 18 |
| `worker.saved` | 2 |
| `recover.begin` | 1 |

## Kills aimed at each dangerous point

A fresh store with some history, then a child that kills itself the first, second or third time it reaches the point.

| Point | Kills | Died at the point | With problems |
| --- | --- | --- | --- |
| `store.put.written` | 10 | 10 | 0 |
| `store.put.committed` | 10 | 10 | 0 |
| `store.forget.written` | 10 | 10 | 0 |
| `store.forget.committed` | 10 | 10 | 0 |
| `worker.applied` | 10 | 10 | 0 |
| `index.save.tmp_written` | 10 | 10 | 0 |
| `index.save.replaced` | 10 | 10 | 0 |
| `worker.saved` | 10 | 10 | 0 |
| `store.prune.written` | 10 | 10 | 0 |
| `store.prune.committed` | 10 | 10 | 0 |
| `recover.loaded` | 10 | 10 | 0 |
| `recover.replayed` | 10 | 10 | 0 |
