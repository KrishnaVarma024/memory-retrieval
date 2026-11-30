# Phase 5: crash tests

1000 random SIGKILLs on one store that lived through all of them (seed 0, synchronous=FULL); 238454 operations acked along the way. After every kill the store was reopened (recovery ran) and checked.

Machine: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, 2 CPUs; 15 minutes.

**Rounds with any problem: 0 of 1000.**

## Where the random kills landed

The last named point the child had reached when the signal arrived.

| Last point reached | Kills |
| --- | --- |
| `store.put.begin` | 222 |
| `store.put.written` | 183 |
| `store.put.committed` | 180 |
| `recover.replayed` | 83 |
| `(before the first point)` | 69 |
| `store.forget.written` | 56 |
| `store.forget.committed` | 49 |
| `worker.applied` | 42 |
| `worker.marked` | 32 |
| `store.forget.begin` | 27 |
| `worker.saved` | 26 |
| `index.save.replaced` | 16 |
| `index.save.tmp_written` | 15 |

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
| `recover.loaded` | 10 | 10 | 0 |
| `recover.replayed` | 10 | 10 | 0 |
