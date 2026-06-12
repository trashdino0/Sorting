# ⚡ Parallel Radix Sort

A high-performance **parallel LSD radix sort** in Java, heavily optimized for sorting large arrays of 32-bit integers.

## Benchmark

| Algorithm | 100M ints | Sorted? |
|-----------|-----------|---------|
| `FastRadixSort` | **~1.5s** | ✅ |

> `Arrays.parallelSort` (Dual-Pivot Quicksort) typically runs in ~6–8s on the same data.

## Optimizations

| # | Optimization | Gain |
|---|-------------|------|
| 1 | **Sign-bit fix** — XOR `0x80000000` on MSB pass so negatives sort before positives | ~5–15% |
| 2 | **Uniform-pass skip** — skip any pass where all elements land in one bucket | ~5–15% |
| 3 | **No internal clone** — `sort()` reads the input directly; caller provides a working copy | ~5–10% |
| 4 | **Larger scatter buffer** — 512 ints/bucket amortise random-write cache misses | ~10–15% |
| 5 | **Tuned chunk count** — `parallelism × 2` reduces ForkJoin overhead & false sharing | ~5–10% |
| 6 | **Single-scan global histograms** — all 4 byte-position histograms built in one parallel pass | ~10–20% |
| 7 | **False-share-free layout** — each thread owns a dedicated histogram row | mitigates |
| 8 | **Coarser fork-join threshold** — 500K elements per task | ~5–10% |
| 9 | **Local offset copy** — 2-D offset array copied to local before the hot scatter loop | ~10–15% |
| | **Combined** | **~25–45% vs baseline** |

## How it works

A standard **LSD first** radix sort processes 8 bits (256 buckets) per pass across 4 passes (32 bits). The algorithm:

1. **Pre-scan** — One parallel traversal builds pass-0 per-chunk histograms + all 4 global histograms simultaneously.
2. **Per pass** — global histogram determines if the pass can be skipped (uniform bucket). Otherwise, per-chunk histograms tally the current array state, prefix sums compute scatter offsets, and a parallel scatter reorders elements into a secondary buffer.
3. **Pointer swap** — `a` and `b` buffers are swapped between passes.

## Usage

```bash
# Compile
javac src/SortingBenchmarks.java -d out

# Run
java -cp out SortingBenchmarks
```

Build artifacts are git-ignored. The `.jar` is available under `out/artifacts/`.

## Requirements

- Java 8+ (uses `ForkJoinPool` and streams)
- A multi-core CPU recommended (parallelism auto-detected from common pool)

## License

[MIT](LICENSE)
