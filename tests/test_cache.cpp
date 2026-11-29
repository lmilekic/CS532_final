#include "../src/cache.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <utility>

// 1. Config & Bitmask Edge Cases
TEST(CacheTest, ConfigAndDecode) {
    CacheConfig bad1;
    bad1.cache_size = 300; // Not power of two
    ASSERT_TRUE(!bad1.finalize());

    CacheConfig bad2;
    bad2.cache_size = 256;
    bad2.line_size = 64;
    bad2.associativity = 8; // cache_size < line_size * assoc
    ASSERT_TRUE(!bad2.finalize());

    // Valid 1-set fully-associative config (index_bits = 0)
    CacheConfig fa;
    fa.cache_size = 256;
    fa.line_size = 64;
    fa.associativity = 4;
    ASSERT_TRUE(fa.finalize());
    ASSERT_EQ(fa.num_sets, 1ULL);
    ASSERT_EQ(fa.index_bits, 0U);
    ASSERT_EQ(fa.offset_bits, 6U);

    CacheConfig invalid_timing;
    invalid_timing.hit_latency_cycles = 0;
    ASSERT_TRUE(!invalid_timing.finalize());

    CacheConfig invalid_bandwidth;
    invalid_bandwidth.dram_bandwidth_bytes_per_cycle = 0;
    ASSERT_TRUE(!invalid_bandwidth.finalize());

    CacheConfig invalid_split;
    invalid_split.split_tensor_buffers = true;
    invalid_split.associativity = 1;
    invalid_split.cache_size = 64;
    ASSERT_TRUE(!invalid_split.finalize());

    DecodedAddress d = decode(0x123456789ABCDEF0ULL, fa);
    ASSERT_EQ(d.offset, 0x30ULL);
    ASSERT_EQ(d.index, 0ULL);
    ASSERT_EQ(d.block_addr, 0x123456789ABCDEF0ULL >> 6);

    // Safe 64-bit mask edge cases
    ASSERT_EQ(make_mask(0), 0ULL);
    ASSERT_EQ(make_mask(64), ~0ULL);
    ASSERT_EQ(make_mask(6), 0x3FULL);
}

TEST(CacheTest, OutputPathEscaping) {
    ASSERT_EQ(json_escape("a\"b\\c\n\t"), "a\\\"b\\\\c\\n\\t");
    ASSERT_EQ(json_escape(std::string("x") + char(1) + "y"), "x\\u0001y");
    ASSERT_EQ(csv_escape("a,b\"c"), "\"a,b\"\"c\"");
    ASSERT_EQ(csv_escape("plain"), "\"plain\"");
}

// 2. Replacement Policies: LRU vs. FIFO
TEST(CacheTest, ReplacementPolicies) {
    // 128B cache, 64B line, 2-way => 1 set (2 ways total)
    auto run_policy = [](ReplPolicy pol) {
        CacheConfig cfg;
        cfg.cache_size = 128;
        cfg.line_size = 64;
        cfg.associativity = 2;
        cfg.policy = pol;
        EXPECT_TRUE(cfg.finalize());

        Cache cache(cfg);
        cache.access(0x00, 4, false); // Miss: insert A (lru=1, fifo=1)
        cache.access(0x40, 4, false); // Miss: insert B (lru=2, fifo=2)
        cache.access(0x00, 4, false); // Hit A: updates LRU (lru=3), keeps FIFO (fifo=1)
        cache.access(0x80, 4, false); // Miss C: LRU evicts B; FIFO evicts A

        bool hit_A;
        bool hit_B;
        if (pol == ReplPolicy::FIFO) {
            hit_B = cache.access(0x40, 4, false);
            hit_A = cache.access(0x00, 4, false);
        } else {
            hit_A = cache.access(0x00, 4, false);
            hit_B = cache.access(0x40, 4, false);
        }
        return std::make_pair(hit_A, hit_B);
    };

    auto [lru_A, lru_B] = run_policy(ReplPolicy::LRU);
    ASSERT_TRUE(lru_A);   // A stayed in cache under LRU
    ASSERT_TRUE(!lru_B);  // B was evicted under LRU

    auto [fifo_A, fifo_B] = run_policy(ReplPolicy::FIFO);
    ASSERT_TRUE(!fifo_A); // A was evicted under FIFO (oldest insertion)
    ASSERT_TRUE(fifo_B);  // B stayed in cache under FIFO
}

// 3. Write-Back, Write-Allocate, and Flush
TEST(CacheTest, WritebackAndFlush) {
    // 64B cache, 64B line, 1-way => 1 set, 1 line total
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    cfg.policy = ReplPolicy::LRU;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Write miss -> Write-Allocate fetches 64B, marks dirty, 0B written yet
    ASSERT_TRUE(!cache.access(0x00, 4, true));
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 64ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);

    // Write hit -> updates in place, no DRAM traffic
    ASSERT_TRUE(cache.access(0x04, 4, true));
    ASSERT_EQ(cache.stats().write_hits, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);

    // Read miss on different tag -> evicts dirty line (writes 64B) + fetches new line (reads 64B)
    ASSERT_TRUE(!cache.access(0x40, 4, false));
    ASSERT_EQ(cache.stats().dirty_evictions, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);

    // Write hit on current line, then end-of-sim flush()
    ASSERT_TRUE(cache.access(0x44, 4, true));
    cache.flush();
    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 128ULL);

    // Second flush should be a no-op since lines are now clean
    cache.flush();
    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
}

TEST(CacheTest, CycleAccounting) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.hit_latency_cycles = 2;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 16;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // 2 hit + 10 miss + 4 transfer
    ASSERT_TRUE(cache.access(0x04, 4, false));  // 2 hit
    ASSERT_TRUE(!cache.access(0x40, 4, true));  // 2 hit + 10 miss + 4 transfer
    cache.flush();                              // 10 miss + 4 transfer

    ASSERT_EQ(cache.stats().total_cycles, 48ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 42ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);
}

// 4. Multi-Byte Unaligned / Line-Crossing Accesses
TEST(CacheTest, LineCrossingSplits) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Warm line 0, then access across it and line 1: one line hit and one miss.
    ASSERT_TRUE(!cache.access(0x00, 4, false));
    ASSERT_TRUE(!cache.access(0x3C, 8, false));
    ASSERT_EQ(cache.stats().total_requests, 2ULL);
    ASSERT_EQ(cache.stats().request_hits, 0ULL);
    ASSERT_EQ(cache.stats().request_misses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);

    // Re-accessing the same straddling address should hit both lines
    ASSERT_TRUE(cache.access(0x3C, 8, false));
    ASSERT_EQ(cache.stats().request_hits, 1ULL);
    ASSERT_EQ(cache.stats().request_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 3ULL);
    ASSERT_TRUE(cache.stats().line_hit_rate() > 0.59 && cache.stats().line_hit_rate() < 0.61);
}

// 5. 3C Miss Classification (Compulsory, Conflict, Capacity)
TEST(CacheTest, Classification3C) {
    // 256B cache, 64B line, 2-way => 2 sets (4 lines total)
    // Set 0 maps addresses with bit 6 == 0 (0x000, 0x080, 0x100, 0x180, 0x200)
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::LRU;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // 3 compulsory misses in Set 0 -> evicts 0x000 from Set 0,
    // BUT 0x000 is still inside the 4-line shadow fully-associative cache!
    cache.access(0x000, 4, false); // Compulsory #1
    cache.access(0x080, 4, false); // Compulsory #2
    cache.access(0x100, 4, false); // Compulsory #3 (evicts 0x000 in 2-way Set 0)

    // Accessing 0x000 again: missed due to 2-way set collision -> CONFLICT MISS
    cache.access(0x000, 4, false);
    ASSERT_EQ(cache.stats().compulsory_misses, 3ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
    ASSERT_EQ(cache.stats().capacity_misses, 0ULL);

    // Now access 2 more unique lines (0x180, 0x200) -> working set is now 5 unique blocks (> 4 lines)
    cache.access(0x180, 4, false); // Compulsory #4
    cache.access(0x200, 4, false); // Compulsory #5 (pushes 0x080 out of 4-line shadow FA cache)

    // Accessing 0x080 again: missed in BOTH 2-way and 4-line FA cache -> CAPACITY MISS
    cache.access(0x080, 4, false);
    ASSERT_EQ(cache.stats().compulsory_misses, 5ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
    ASSERT_EQ(cache.stats().capacity_misses, 1ULL);
}

// 6. 16-Byte Binary Trace Struct & File Ingestion
TEST(CacheTest, BinaryTraceIngestion) {
    ASSERT_EQ(sizeof(TraceEntry), 16ULL);

    const std::string tmp_file = "ut_temp_trace.bin";
    {
        std::ofstream out(tmp_file, std::ios::binary);
        TraceEntry entries[3] = {
            {0x100000000ULL, 0, 0, 4, 1}, // Read  A[0]
            {0x100000004ULL, 0, 0, 4, 1}, // Read  A[1] (same 64B line -> hit)
            {0x300000000ULL, 1, 0, 4, 3}, // Write C[0] (write miss)
        };
        out.write(reinterpret_cast<const char*>(entries), sizeof(entries));
    }

    CacheConfig cfg;
    cfg.cache_size = 1024;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    std::ifstream in(tmp_file, std::ios::binary);
    TraceEntry e;
    while (in.read(reinterpret_cast<char*>(&e), sizeof(TraceEntry))) {
        cache.access(e.address, e.size, e.op == 1);
    }
    in.close();
    std::remove(tmp_file.c_str());

    ASSERT_EQ(cache.stats().total_requests, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
    ASSERT_EQ(cache.stats().compulsory_misses, 2ULL);
}

TEST(CacheTest, DirectMappedConflicts) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Miss A
    ASSERT_TRUE(!cache.access(0x80, 4, false)); // Miss B, evicts A
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Miss A again
    ASSERT_TRUE(cache.access(0x00, 4, false));  // Hit A

    ASSERT_EQ(cache.stats().read_misses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
}

TEST(CacheTest, MultiSetIsolation) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Set 0
    ASSERT_TRUE(!cache.access(0x40, 4, false)); // Set 1
    ASSERT_TRUE(!cache.access(0x80, 4, false)); // Evicts 0x00 from Set 0

    ASSERT_TRUE(cache.access(0x40, 4, false));  // Set 1 is unaffected
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Set 0 was evicted

    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
}

TEST(CacheTest, TensorBufferPartitions) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x1040, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));

    ASSERT_TRUE(cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 6ULL);
}

TEST(CacheTest, SplitBuffersSharedTagFindsExistingLine) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, 0));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));

    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().read_hits, 2ULL);
    ASSERT_EQ(cache.stats().compulsory_misses, 1ULL);
}

TEST(CacheTest, OutputStreamingBypass) {
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    cfg.bypass_output = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x00, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x3E, 4, true, TENSOR_TAG_OUTPUT));
    ASSERT_TRUE(cache.access(0x00, 4, false, TENSOR_TAG_ACTIVATION));

    ASSERT_EQ(cache.stats().total_requests, 3ULL);
    ASSERT_EQ(cache.stats().line_accesses, 4ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().bypassed_bytes, 4ULL);
    ASSERT_EQ(cache.stats().bypass_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 64ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 4ULL);
    ASSERT_EQ(cache.stats().clean_evictions, 0ULL);
    ASSERT_EQ(cache.stats().dirty_evictions, 0ULL);
    ASSERT_EQ(
        cache.stats().read_misses + cache.stats().write_misses - cache.stats().bypass_misses,
        cache.stats().compulsory_misses + cache.stats().conflict_misses +
            cache.stats().capacity_misses);
}

TEST(CacheTest, StridePrefetcherMetrics) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);
    ASSERT_EQ(cache.stats().total_cycles, 6ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 3ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);

    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT, 1));
    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().read_misses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 2ULL);
    ASSERT_EQ(cache.stats().prefetches_issued, 2ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 320ULL);
    ASSERT_EQ(cache.stats().total_cycles, 8ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 3ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);
    ASSERT_EQ(cache.stats().prefetch_lateness_cycles, 0ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_accuracy() - 0.5) < 0.0001);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_coverage() - 0.25) < 0.0001);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles() - 1.0) < 0.0001);
    ASSERT_EQ(
        cache.stats().read_misses + cache.stats().write_misses,
        cache.stats().compulsory_misses + cache.stats().conflict_misses +
            cache.stats().capacity_misses);
}

TEST(CacheTest, LatePrefetchStallsOnDemand) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 8;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().total_cycles, 57ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 54ULL);

    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_lateness_cycles, 7ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 61ULL);
    ASSERT_EQ(cache.stats().total_cycles, 65ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles() + 7.0) < 0.0001);
}

TEST(CacheTest, PrefetchOverlapsTriggeringMissLatency) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 36ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 33ULL);

    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 33ULL);
    ASSERT_EQ(cache.stats().total_cycles, 37ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles()) < 0.0001);
}

TEST(CacheTest, PrefetchReservesBandwidthForDemand) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 8;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 27ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 24ULL);
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);

    ASSERT_TRUE(!cache.access(0x100, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 43ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 39ULL);
}

TEST(CacheTest, EvictedPendingPrefetchIsNotUseful) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 1000;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    for (uint64_t block : {0ULL, 1ULL, 2ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL}) {
        ASSERT_TRUE(!cache.access(block * 64, 4, false, 0));
    }

    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);

    for (uint64_t block : {0ULL, 1ULL, 2ULL, 5ULL, 6ULL, 7ULL, 8ULL}) {
        ASSERT_TRUE(cache.access(block * 64, 4, false, 0));
    }
    ASSERT_TRUE(!cache.access(0x240, 4, false, 0));
    ASSERT_TRUE(!cache.access(0x0C0, 4, false, 0));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);
}

TEST(CacheTest, ZeroSizeAccess) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x00, 0, false));
    ASSERT_TRUE(cache.access(0x00, 0, false));

    ASSERT_EQ(cache.stats().total_requests, 2ULL);
    ASSERT_EQ(cache.stats().line_accesses, 2ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
}

TEST(CacheTest, CacheLineBoundaries) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Last byte of line 0
    ASSERT_TRUE(!cache.access(63, 1, false));

    // First byte of line 1
    ASSERT_TRUE(!cache.access(64, 1, false));

    // Access ending exactly at boundary
    ASSERT_TRUE(cache.access(60, 4, false));

    ASSERT_EQ(cache.stats().line_accesses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 0ULL);
}

TEST(CacheTest, MultiLineAllMisses) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x3C, 8, false));

    ASSERT_EQ(cache.stats().total_requests, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
}

TEST(CacheTest, ReadWriteInteractions) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Read miss
    ASSERT_TRUE(!cache.access(0x00, 4, false));

    // Write hit
    ASSERT_TRUE(cache.access(0x04, 4, true));

    // Read hit
    ASSERT_TRUE(cache.access(0x08, 4, false));

    // Write hit
    ASSERT_TRUE(cache.access(0x0C, 4, true));

    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 0ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().write_hits, 2ULL);

    // One dirty line should be written during flush
    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);
}

TEST(CacheTest, CleanEviction) {
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false); // Clean line
    cache.access(0x40, 4, false); // Evicts clean line

    ASSERT_EQ(cache.stats().clean_evictions, 1ULL);
    ASSERT_EQ(cache.stats().dirty_evictions, 0ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
}

TEST(CacheTest, MultipleDirtyLinesFlush) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, true);
    cache.access(0x40, 4, true);
    cache.access(0x80, 4, true);

    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 3ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 192ULL);

    // Flushing again must not write anything additional
    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 3ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 192ULL);
}

TEST(CacheTest, FifoRepeatedHits) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::FIFO;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false); // A inserted
    cache.access(0x40, 4, false); // B inserted

    cache.access(0x00, 4, false); // Hit A
    cache.access(0x00, 4, false); // Hit A again
    cache.access(0x00, 4, false); // Hit A again

    cache.access(0x80, 4, false); // Evicts A, not B

    ASSERT_TRUE(cache.access(0x40, 4, false));
    ASSERT_TRUE(!cache.access(0x00, 4, false));
}

TEST(CacheTest, FullyAssociativeBehavior) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x000, 4, false);
    cache.access(0x040, 4, false);
    cache.access(0x080, 4, false);
    cache.access(0x0C0, 4, false);

    // All four lines should coexist
    ASSERT_TRUE(cache.access(0x000, 4, false));
    ASSERT_TRUE(cache.access(0x040, 4, false));
    ASSERT_TRUE(cache.access(0x080, 4, false));
    ASSERT_TRUE(cache.access(0x0C0, 4, false));

    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().read_hits, 4ULL);
}

TEST(CacheTest, MaxAddress) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    uint64_t addr = UINT64_MAX;

    ASSERT_TRUE(!cache.access(addr, 1, false));
    ASSERT_TRUE(cache.access(addr, 1, false));

    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
}

TEST(CacheTest, LargeAccess) {
    CacheConfig cfg;
    cfg.cache_size = 4096;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0, 256, false);

    ASSERT_EQ(cache.stats().total_requests, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 4ULL);
    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 256ULL);
}

TEST(CacheTest, StatisticsInvariants) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false);
    cache.access(0x04, 4, true);
    cache.access(0x40, 4, false);
    cache.access(0x80, 4, true);
    cache.access(0x00, 4, false);

    const Stats& s = cache.stats();

    ASSERT_EQ(
        s.line_accesses,
        s.read_hits + s.write_hits +
        s.read_misses + s.write_misses
    );

    ASSERT_EQ(
        s.read_misses + s.write_misses,
        s.compulsory_misses +
        s.conflict_misses +
        s.capacity_misses +
        s.bypass_misses
    );
}

TEST(CacheTest, RandomReproducibility) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::RANDOM;
    ASSERT_TRUE(cfg.finalize());

    Cache a(cfg);
    Cache b(cfg);

    uint64_t addresses[] = {
        0x00, 0x40, 0x80, 0xC0,
        0x100, 0x00, 0x40, 0x80
    };

    for (uint64_t addr : addresses) {
        a.access(addr, 4, false);
        b.access(addr, 4, false);
    }

    ASSERT_EQ(a.stats().read_hits, b.stats().read_hits);
    ASSERT_EQ(a.stats().read_misses, b.stats().read_misses);
    ASSERT_EQ(a.stats().clean_evictions, b.stats().clean_evictions);
}
