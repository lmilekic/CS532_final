#include "../src/cache.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Lightweight test assertion macro with line numbers
#define ASSERT_EQ(actual, expected)                                                      \
    do {                                                                                 \
        auto _a = (actual);                                                              \
        auto _e = (expected);                                                            \
        if (_a != _e) {                                                                  \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> Expected "     \
                      << _e << ", got " << _a << "\n";                                   \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define ASSERT_TRUE(cond)                                                                \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> Condition '"   \
                      << #cond << "' failed\n";                                          \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// 1. Config & Bitmask Edge Cases
void test_config_and_decode() {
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

    DecodedAddress d = decode(0x123456789ABCDEF0ULL, fa);
    ASSERT_EQ(d.offset, 0x30ULL);
    ASSERT_EQ(d.index, 0ULL);
    ASSERT_EQ(d.block_addr, 0x123456789ABCDEF0ULL >> 6);

    // Safe 64-bit mask edge cases
    ASSERT_EQ(make_mask(0), 0ULL);
    ASSERT_EQ(make_mask(64), ~0ULL);
    ASSERT_EQ(make_mask(6), 0x3FULL);
}

void test_output_path_escaping() {
    ASSERT_EQ(json_escape("a\"b\\c\n\t"), "a\\\"b\\\\c\\n\\t");
    ASSERT_EQ(json_escape(std::string("x") + char(1) + "y"), "x\\u0001y");
    ASSERT_EQ(csv_escape("a,b\"c"), "\"a,b\"\"c\"");
    ASSERT_EQ(csv_escape("plain"), "\"plain\"");
}

// 2. Replacement Policies: LRU vs. FIFO
void test_replacement_policies() {
    // 128B cache, 64B line, 2-way => 1 set (2 ways total)
    auto run_policy = [](ReplPolicy pol) {
        CacheConfig cfg;
        cfg.cache_size = 128;
        cfg.line_size = 64;
        cfg.associativity = 2;
        cfg.policy = pol;
        ASSERT_TRUE(cfg.finalize());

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
void test_writeback_and_flush() {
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

// 4. Multi-Byte Unaligned / Line-Crossing Accesses
void test_line_crossing_splits() {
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
void test_3c_classification() {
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
void test_binary_trace_ingestion() {
    ASSERT_EQ(sizeof(TraceEntry), 16ULL);

    const std::string tmp_file = "ut_temp_trace.bin";
    {
        std::ofstream out(tmp_file, std::ios::binary);
        TraceEntry entries[3] = {
            {0, 0, 0, 4, 0x10000000ULL}, // Read  A[0]
            {0, 0, 0, 4, 0x10000004ULL}, // Read  A[1] (same 64B line -> hit)
            {64, 1, 0, 4, 0x30000000ULL}, // Write C[0] (write miss)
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

void test_direct_mapped_conflicts() {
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

void test_zero_size_access() {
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

void test_cache_line_boundaries() {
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

void test_multi_line_all_misses() {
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

void test_read_write_interactions() {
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

void test_clean_eviction() {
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

void test_multiple_dirty_lines_flush() {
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

void test_fifo_repeated_hits() {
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

void test_fully_associative_behavior() {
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

void test_max_address() {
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

void test_large_access() {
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

void test_statistics_invariants() {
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
        s.capacity_misses
    );
}

void test_random_reproducibility() {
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

int main() {
    test_config_and_decode();
    test_output_path_escaping();
    test_replacement_policies();
    test_writeback_and_flush();
    test_line_crossing_splits();
    test_3c_classification();
    test_binary_trace_ingestion();
    test_direct_mapped_conflicts();
    test_zero_size_access();
    test_cache_line_boundaries();
    test_multi_line_all_misses();
    test_read_write_interactions();
    test_clean_eviction();
    test_multiple_dirty_lines_flush();
    test_fifo_repeated_hits();
    test_fully_associative_behavior();
    test_max_address();
    test_large_access();
    test_statistics_invariants();
    test_random_reproducibility();

    std::cout << "All 20 cache unit tests passed!\n";
    return 0;
}