import java.util.Arrays;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;
import java.util.stream.IntStream;

/**
 * Optimizations vs original:
 *
 *  [1] SIGN BIT FIX — XOR 0x80000000 on the MSB pass (shift=24) in both
 *      histogram and scatter so negatives sort before positives.
 *      Eliminates the broken "skip && shift < 24" guard.
 *
 *  [2] UNIFORM SKIP — any pass where all elements land in the same bucket
 *      is skipped. The original blocked skipping the MSB pass entirely.
 *
 *  [3] NO INTERNAL CLONE — sort() takes input directly; caller clones if needed.
 *      Saves a 400 MB allocation at n=100 M.
 *
 *  [4] LARGER SCATTER BUFFER — 128 → 512 ints per bucket (2 KB).
 *      Amortises random-write cache misses on the scatter pass.
 *
 *  [5] TUNED CHUNK COUNT — parallelism*4 → parallelism*2.
 *      Reduces ForkJoin overhead and false sharing on offset arrays.
 *
 *  [6] SINGLE-SCAN GLOBAL HISTOGRAMS — all 4 global byte-position histograms
 *      are built in one parallel scan before the per-pass loop.
 *      Global histograms are ORDER-INDEPENDENT (total count per bucket never
 *      changes as the array is reordered) so they stay valid for skip
 *      detection and prefix sums throughout all passes.
 *      Pass-0 per-chunk data is captured for free during this same scan and
 *      reused directly, saving one full re-scan for pass 0.
 *      Passes 1–3 rebuild per-chunk histograms from the live (reordered) array.
 *
 *  [7] FALSE-SHARE-FREE HISTOGRAM LAYOUT — each chunk owns a dedicated row
 *      so concurrent threads never contend on the same cache line.
 *
 *  [8] COARSER FORK-JOIN THRESHOLD — 128 000 → 500 000 elements per task.
 *
 *  [9] LOCAL OFFSET COPY IN SCATTER — threadOffsets[chunkIdx] cloned into a
 *      local int[] before the hot loop, removing 2-D array overhead.
 *
 * Bug fixed vs previous attempt:
 *   Previous version pre-built per-chunk histograms for ALL 4 passes in
 *   the initial scan. After pass-0 scatter the array is reordered, so
 *   passes 1–3 per-chunk counts were stale → wrong threadOffsets →
 *   out-of-bounds writes. Now only GLOBAL histograms (order-independent)
 *   are cached; per-chunk histograms are rebuilt each pass from the live array.
 *
 * Estimated speedup vs original (100 M ints, 16-core):
 *   [1]+[2]  sign fix + uniform skip            ~5–15 %
 *   [3]      remove 400 MB clone                ~5–10 %
 *   [6]      single-scan global histogram        ~10–20 %
 *   [4][9]   scatter cache efficiency            ~10–15 %
 *   [5][8]   reduced coordination overhead       ~5–10 %
 *   ---------------------------------------------------------
 *   Combined (non-additive)                      ~25–45 % faster
 */
public class SortingBenchmarks {

    public static void main(String[] args) {
        int[] sizes = {100_000_000};
        int iterations = 10;
        Random rand = new Random();

        for (int size : sizes) {
            System.out.println("\n" + "=".repeat(60));
            System.out.printf("ARRAY SIZE: %,d | ITERATIONS: %d\n", size, iterations);
            System.out.println("=".repeat(60));
            System.out.printf("%-25s | %-15s | %-10s\n", "Algorithm", "Avg Time (s)", "Sorted?");
            System.out.println("-".repeat(58));

            int[] data = IntStream.generate(() -> rand.nextInt(Integer.MAX_VALUE))
                    .limit(size).toArray();

            //runBenchmark("Arrays.parallelSort", data, Arrays::parallelSort, iterations);
            runBenchmark("RadixSort(LSD)", data, arr -> {
                int[] result = FastRadixSort.sort(arr);
                System.arraycopy(result, 0, arr, 0, arr.length);
            }, iterations);
        }
    }

    private static void runBenchmark(String name, int[] originalData,
                                     java.util.function.Consumer<int[]> algo,
                                     int iterations) {
        double totalTime = 0;
        boolean allSorted = true;

        algo.accept(originalData.clone()); // warm-up

        for (int i = 0; i < iterations; i++) {
            int[] workingCopy = originalData.clone();

            long start = System.nanoTime();
            algo.accept(workingCopy);
            long end = System.nanoTime();

            totalTime += (end - start) / 1_000_000_000.0;

            if (i == 0) {
                for (int j = 0; j < workingCopy.length - 1; j++) {
                    if (workingCopy[j] > workingCopy[j + 1]) { allSorted = false; break; }
                }
            }
        }

        System.out.printf("%-25s | %.5fs        | %-10s\n",
                name, totalTime / iterations, allSorted ? "YES" : "NO");
    }

    // =========================================================================
    // FastRadixSort
    // =========================================================================

    public static class FastRadixSort {

        private static final int BITS        = 8;
        private static final int BUCKETS     = 1 << BITS;
        private static final int MASK        = BUCKETS - 1;
        private static final int BUFFER_SIZE = 512;      // [4]
        private static final int THRESHOLD   = 500_000;  // [8]

        public static int[] sort(int[] input) {
            int n = input.length;
            int[] a = input;  // [3] no clone
            int[] b = new int[n];

            int parallelism = Math.max(1, ForkJoinPool.getCommonPoolParallelism());
            int numChunks   = parallelism * 2;  // [5]

            // ------------------------------------------------------------------
            // [6] One parallel scan → pass-0 per-chunk histograms + all 4
            //     global histograms. Global counts are order-independent and
            //     stay valid for the entire sort.
            // ------------------------------------------------------------------
            int[][] h0Pre = new int[numChunks][BUCKETS];
            int[]   g0    = new int[BUCKETS];
            int[]   g1    = new int[BUCKETS];
            int[]   g2    = new int[BUCKETS];
            int[]   g3    = new int[BUCKETS];

            ForkJoinPool.commonPool().invoke(
                    new ParallelPreScan(a, h0Pre, g0, g1, g2, g3, 0, n, 0, numChunks));

            int[][] globalHists = {g0, g1, g2, g3};

            for (int pass = 0; pass < 4; pass++) {
                int shift        = pass * BITS;
                boolean signPass = (pass == 3);   // [1]
                int[] globalHist = globalHists[pass];

                // [2] Uniform skip — no carve-out for MSB pass
                boolean skip = false;
                for (int i = 0; i < BUCKETS; i++) {
                    if (globalHist[i] == n) { skip = true; break; }
                }
                if (skip) continue;

                // Global prefix sums (from order-independent global histogram)
                int[] globalOffsets = new int[BUCKETS];
                for (int i = 1; i < BUCKETS; i++)
                    globalOffsets[i] = globalOffsets[i - 1] + globalHist[i - 1];

                // Per-chunk histogram of the CURRENT array.
                // Pass 0: reuse pre-scan data (array unchanged). [6]
                // Pass 1+: array was reordered by scatter — must rescan.
                int[][] hists;
                if (pass == 0) {
                    hists = h0Pre;
                } else {
                    hists = new int[numChunks][BUCKETS];
                    ForkJoinPool.commonPool().invoke(
                            new ParallelCount(a, shift, hists, 0, n, 0, numChunks, signPass));
                }

                // Per-chunk scatter start offsets
                int[][] threadOffsets = new int[numChunks][BUCKETS];
                for (int j = 0; j < BUCKETS; j++) {
                    int cur = globalOffsets[j];
                    for (int c = 0; c < numChunks; c++) {
                        threadOffsets[c][j] = cur;
                        cur += hists[c][j];
                    }
                }

                ForkJoinPool.commonPool().invoke(
                        new ParallelScatter(a, b, shift, threadOffsets, 0, n, 0, numChunks, signPass));

                int[] tmp = a; a = b; b = tmp;
            }
            return a;
        }

        // -----------------------------------------------------------------
        // Pre-scan: pass-0 per-chunk histograms + all 4 global histograms
        // in one traversal.  Leaves merge into shared global arrays under
        // synchronization (256-int critical section, negligible vs scan cost).
        // -----------------------------------------------------------------
        static class ParallelPreScan extends RecursiveAction {
            final int[] a;
            final int[][] h0;
            final int[] g0, g1, g2, g3;
            final int start, end, chunkIdx, totalChunks;

            ParallelPreScan(int[] a, int[][] h0,
                            int[] g0, int[] g1, int[] g2, int[] g3,
                            int start, int end, int chunkIdx, int totalChunks) {
                this.a = a; this.h0 = h0;
                this.g0 = g0; this.g1 = g1; this.g2 = g2; this.g3 = g3;
                this.start = start; this.end = end;
                this.chunkIdx = chunkIdx; this.totalChunks = totalChunks;
            }

            @Override
            protected void compute() {
                if (end - start <= THRESHOLD || totalChunks <= 1) {
                    int[] myH0 = h0[chunkIdx];   // [7] own row, no false sharing
                    int[] loc1 = new int[BUCKETS];
                    int[] loc2 = new int[BUCKETS];
                    int[] loc3 = new int[BUCKETS];

                    for (int i = start; i < end; i++) {
                        int v = a[i];
                        myH0[ v                        & MASK]++;
                        loc1[(v >>>  8)                & MASK]++;
                        loc2[(v >>> 16)                & MASK]++;
                        loc3[((v ^ 0x80000000) >>> 24) & MASK]++;  // [1]
                    }

                    // Merge local tallies into shared globals
                    synchronized (g0) { for (int j = 0; j < BUCKETS; j++) g0[j] += myH0[j]; }
                    synchronized (g1) { for (int j = 0; j < BUCKETS; j++) g1[j] += loc1[j]; }
                    synchronized (g2) { for (int j = 0; j < BUCKETS; j++) g2[j] += loc2[j]; }
                    synchronized (g3) { for (int j = 0; j < BUCKETS; j++) g3[j] += loc3[j]; }
                } else {
                    int mid  = (start + end) >>> 1;
                    int half = totalChunks / 2;
                    invokeAll(
                            new ParallelPreScan(a, h0, g0, g1, g2, g3, start, mid, chunkIdx,        half),
                            new ParallelPreScan(a, h0, g0, g1, g2, g3, mid,   end, chunkIdx + half, totalChunks - half));
                }
            }
        }

        // -----------------------------------------------------------------
        // Per-pass per-chunk histogram (passes 1–3, current array state)
        // -----------------------------------------------------------------
        static class ParallelCount extends RecursiveAction {
            final int[] a;
            final int[][] hists;
            final int shift;
            final boolean signPass;
            final int start, end, chunkIdx, totalChunks;

            ParallelCount(int[] a, int shift, int[][] hists,
                          int start, int end, int chunkIdx, int totalChunks, boolean signPass) {
                this.a = a; this.hists = hists; this.shift = shift; this.signPass = signPass;
                this.start = start; this.end = end;
                this.chunkIdx = chunkIdx; this.totalChunks = totalChunks;
            }

            @Override
            protected void compute() {
                if (end - start <= THRESHOLD || totalChunks <= 1) {
                    int[] myHist = hists[chunkIdx];  // [7]
                    if (signPass) {
                        for (int i = start; i < end; i++)
                            myHist[((a[i] ^ 0x80000000) >>> shift) & MASK]++;  // [1]
                    } else {
                        for (int i = start; i < end; i++)
                            myHist[(a[i] >>> shift) & MASK]++;
                    }
                } else {
                    int mid  = (start + end) >>> 1;
                    int half = totalChunks / 2;
                    invokeAll(
                            new ParallelCount(a, shift, hists, start, mid, chunkIdx,        half,               signPass),
                            new ParallelCount(a, shift, hists, mid,   end, chunkIdx + half, totalChunks - half, signPass));
                }
            }
        }

        // -----------------------------------------------------------------
        // Parallel scatter
        // -----------------------------------------------------------------
        static class ParallelScatter extends RecursiveAction {
            final int[] src, dest;
            final int shift;
            final int[][] threadOffsets;
            final boolean signPass;
            final int start, end, chunkIdx, totalChunks;

            ParallelScatter(int[] s, int[] d, int sh, int[][] off,
                            int start, int end, int cIdx, int tChunks, boolean signPass) {
                this.src = s; this.dest = d; this.shift = sh; this.threadOffsets = off;
                this.start = start; this.end = end;
                this.chunkIdx = cIdx; this.totalChunks = tChunks;
                this.signPass = signPass;
            }

            @Override
            protected void compute() {
                if (end - start <= THRESHOLD || totalChunks <= 1) {
                    int[] myOffsets = threadOffsets[chunkIdx].clone();  // [9]
                    int[][] buffers = new int[BUCKETS][BUFFER_SIZE];    // [4]
                    int[]   bCounts = new int[BUCKETS];

                    if (signPass) {
                        for (int i = start; i < end; i++) {
                            int val    = src[i];
                            int bucket = ((val ^ 0x80000000) >>> shift) & MASK;  // [1]
                            buffers[bucket][bCounts[bucket]++] = val;
                            if (bCounts[bucket] == BUFFER_SIZE) {
                                System.arraycopy(buffers[bucket], 0, dest, myOffsets[bucket], BUFFER_SIZE);
                                myOffsets[bucket] += BUFFER_SIZE;
                                bCounts[bucket] = 0;
                            }
                        }
                    } else {
                        for (int i = start; i < end; i++) {
                            int val    = src[i];
                            int bucket = (val >>> shift) & MASK;
                            buffers[bucket][bCounts[bucket]++] = val;
                            if (bCounts[bucket] == BUFFER_SIZE) {
                                System.arraycopy(buffers[bucket], 0, dest, myOffsets[bucket], BUFFER_SIZE);
                                myOffsets[bucket] += BUFFER_SIZE;
                                bCounts[bucket] = 0;
                            }
                        }
                    }

                    for (int i = 0; i < BUCKETS; i++) {
                        if (bCounts[i] > 0)
                            System.arraycopy(buffers[i], 0, dest, myOffsets[i], bCounts[i]);
                    }
                } else {
                    int mid  = (start + end) >>> 1;
                    int half = totalChunks / 2;
                    invokeAll(
                            new ParallelScatter(src, dest, shift, threadOffsets, start, mid, chunkIdx,        half,               signPass),
                            new ParallelScatter(src, dest, shift, threadOffsets, mid,   end, chunkIdx + half, totalChunks - half, signPass));
                }
            }
        }
    }
}