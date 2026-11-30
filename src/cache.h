#ifndef CACHE_H
#define CACHE_H

#include <cstdint>
#include <cstddef>
#include <limits>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <istream>
#include <list>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

inline std::string json_escape(const std::string& value) {
    std::string escaped;
    const char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b"; break;
            case '\f': escaped += "\\f"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (ch < 0x20) {
                    escaped += "\\u00";
                    escaped += hex[ch >> 4];
                    escaped += hex[ch & 0x0f];
                } else {
                    escaped += static_cast<char>(ch);
                }
        }
    }
    return escaped;
}

inline std::string csv_escape(const std::string& value) {
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') escaped += '"';
        escaped += ch;
    }
    escaped += '"';
    return escaped;
}

enum class ReplPolicy { LRU, FIFO, RANDOM };
enum class OutputFormat { TEXT, JSON, CSV };

constexpr uint32_t TENSOR_TAG_ACTIVATION = 1;
constexpr uint32_t TENSOR_TAG_WEIGHT = 2;
constexpr uint32_t TENSOR_TAG_OUTPUT = 3;

// ---- 16-Byte Binary Trace Record -------------------------------------------
#pragma pack(push, 1)
struct TraceEntry {
    uint64_t address;     // Bytes 0..7:   64-bit memory address
    uint8_t  op;          // Byte  8:      0/R/r = read, 1/W/w = write
    uint8_t  core_id;     // Byte  9:      Core identifier
    uint16_t size;        // Bytes 10..11: Access size in bytes
    uint32_t tensor_tag;  // Bytes 12..15: Tensor ID (0, 1, 2...)
};
#pragma pack(pop)
static_assert(sizeof(TraceEntry) == 16, "TraceEntry must be exactly 16 bytes");

inline uint64_t load_little_endian(const uint8_t* bytes, size_t width) {
    if (width > sizeof(uint64_t)) {
        throw std::invalid_argument("Little-endian integer width exceeds 64 bits.");
    }
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= static_cast<uint64_t>(bytes[i]) << (i * 8);
    }
    return value;
}

inline TraceEntry decode_trace_entry(const uint8_t* bytes) {
    return {
        load_little_endian(bytes, 8),
        bytes[8],
        bytes[9],
        static_cast<uint16_t>(load_little_endian(bytes + 10, 2)),
        static_cast<uint32_t>(load_little_endian(bytes + 12, 4)),
    };
}

// ---- Safe Bitmask Helper (avoids 1ULL << 64 UB) ----------------------------
inline uint64_t make_mask(uint32_t bits) {
    if (bits == 0) return 0ULL;
    if (bits >= 64) return ~0ULL;
    return (1ULL << bits) - 1ULL;
}

namespace cache_detail {
inline uint64_t checked_counter_add(uint64_t value, uint64_t increment) {
    if (increment > std::numeric_limits<uint64_t>::max() - value) {
        throw std::overflow_error("simulated counter overflow");
    }
    return value + increment;
}
} // namespace cache_detail

// ---- Config + decode --------------------------------------------------------
struct CacheConfig {
    uint64_t cache_size = 32768;
    uint64_t line_size = 64;
    uint32_t associativity = 8;
    uint64_t hit_latency_cycles = 1;
    uint64_t miss_penalty_cycles = 100;
    uint64_t dram_bandwidth_bytes_per_cycle = 16;
    ReplPolicy policy = ReplPolicy::LRU;
    bool flush_at_end = false;
    bool split_tensor_buffers = false;
    uint32_t weight_ways = 0;
    bool bypass_output = false;
    bool stride_prefetch_enabled = false;
    uint32_t prefetch_distance = 1;

    std::string trace_path = "";
    OutputFormat out_fmt = OutputFormat::TEXT;
    bool csv_header = true;
    uint64_t dump_entries = 0;

    uint64_t num_sets = 0;
    uint32_t offset_bits = 0;
    uint32_t index_bits = 0;

    static uint32_t log2_of(uint64_t x) {
        uint32_t n = 0;
        while (x > 1) { x >>= 1; ++n; }
        return n;
    }
    static bool is_power_of_two(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

    bool finalize() {
        if (!is_power_of_two(line_size) || associativity == 0) {
            return false;
        }
        if (hit_latency_cycles == 0 || dram_bandwidth_bytes_per_cycle == 0) return false;
        if (split_tensor_buffers) {
            const uint32_t partitioned_weight_ways =
                weight_ways == 0 ? associativity / 2 : weight_ways;
            if (associativity < 2 || partitioned_weight_ways == 0 ||
                partitioned_weight_ways >= associativity) {
                return false;
            }
        }
        if (stride_prefetch_enabled && prefetch_distance == 0) return false;
        if (line_size > std::numeric_limits<uint64_t>::max() / associativity) return false;
        uint64_t set_lines = line_size * associativity;
        if (cache_size < set_lines || cache_size % set_lines != 0) return false;
        num_sets = cache_size / set_lines;
        if (!is_power_of_two(num_sets)) return false;
        offset_bits = log2_of(line_size);
        index_bits = log2_of(num_sets);
        return true;
    }

    const char* policy_name() const {
        switch (policy) {
            case ReplPolicy::LRU:    return "LRU";
            case ReplPolicy::FIFO:   return "FIFO";
            case ReplPolicy::RANDOM: return "RANDOM";
        }
        return "UNKNOWN";
    }

    uint32_t resolved_weight_ways() const {
        return weight_ways == 0 ? associativity / 2 : weight_ways;
    }
};

struct DecodedAddress { uint64_t tag, index, offset, block_addr; };

inline DecodedAddress decode(uint64_t address, const CacheConfig& cfg) {
    DecodedAddress d;
    d.offset = address & make_mask(cfg.offset_bits);
    d.index = (address >> cfg.offset_bits) & make_mask(cfg.index_bits);
    uint32_t tag_shift = cfg.offset_bits + cfg.index_bits;
    d.tag = (tag_shift >= 64) ? 0ULL : (address >> tag_shift);
    d.block_addr = (cfg.offset_bits >= 64) ? 0ULL : (address >> cfg.offset_bits);
    return d;
}

// ---- Shadow Fully-Associative LRU Cache (for 3C classification) ------------
class ShadowFullyAssocLRU {
public:
    explicit ShadowFullyAssocLRU(size_t total_lines) : capacity_(total_lines) {}

    bool access(uint64_t block_addr) {
        if (capacity_ == 0) return false;
        auto it = map_.find(block_addr);
        if (it != map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            return true;
        }
        if (lru_list_.size() >= capacity_) {
            uint64_t victim = lru_list_.back();
            lru_list_.pop_back();
            map_.erase(victim);
        }
        lru_list_.push_front(block_addr);
        map_[block_addr] = lru_list_.begin();
        return false;
    }

private:
    size_t capacity_;
    std::list<uint64_t> lru_list_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> map_;
};

// ---- Counters ---------------------------------------------------------------
struct Stats {
    uint64_t total_requests = 0;
    uint64_t request_hits = 0;
    uint64_t request_misses = 0;
    uint64_t line_accesses = 0;
    uint64_t split_accesses = 0;

    uint64_t read_hits = 0, write_hits = 0;
    uint64_t read_misses = 0, write_misses = 0;

    // 3C Miss Classification
    uint64_t compulsory_misses = 0;
    uint64_t capacity_misses = 0;
    uint64_t conflict_misses = 0;

    uint64_t clean_evictions = 0;
    uint64_t dirty_evictions = 0;
    uint64_t flushed_dirty_lines = 0;
    uint64_t dram_bytes_read = 0;
    uint64_t dram_bytes_written = 0;
    uint64_t total_cycles = 0;
    uint64_t memory_stall_cycles = 0;
    uint64_t bypassed_bytes = 0;
    uint64_t bypass_misses = 0;
    uint64_t prefetches_issued = 0;
    uint64_t prefetches_useful = 0;
    uint64_t prefetch_lead_cycles = 0;
    uint64_t prefetch_late_uses = 0;
    uint64_t prefetch_lateness_cycles = 0;

    // Hit rate across individual cache-line accesses.
    double line_hit_rate() const {
        const long double hits =
            static_cast<long double>(read_hits) + static_cast<long double>(write_hits);
        const long double total = hits +
            static_cast<long double>(read_misses) + static_cast<long double>(write_misses);
        return total == 0.0L ? 0.0 : static_cast<double>(hits / total);
    }

    // Kept as a source-compatible alias; this is also a line-based rate.
    double hit_rate() const { return line_hit_rate(); }

    double prefetch_accuracy() const {
        return prefetches_issued == 0
            ? 0.0
            : static_cast<double>(prefetches_useful) / prefetches_issued;
    }

    double prefetch_coverage() const {
        const long double demand_misses =
            static_cast<long double>(read_misses) +
            static_cast<long double>(write_misses) -
            static_cast<long double>(bypass_misses);
        const long double covered_or_missed =
            demand_misses + static_cast<long double>(prefetches_useful);
        return covered_or_missed == 0.0L
            ? 0.0
            : static_cast<double>(
                static_cast<long double>(prefetches_useful) / covered_or_missed);
    }

    double prefetch_timeliness_cycles() const {
        return prefetches_useful == 0
            ? 0.0
            : (static_cast<double>(prefetch_lead_cycles) -
               static_cast<double>(prefetch_lateness_cycles)) / prefetches_useful;
    }
};

// ---- One cache line ---------------------------------------------------------
struct CacheLine {
    uint64_t tag = 0;
    bool valid = false;
    bool dirty = false;
    bool prefetched = false;
    uint64_t ready_cycle = 0;
    uint64_t lru_counter = 0;
    uint64_t fifo_stamp = 0;
};

// ---- One set ----------------------------------------------------------------
class CacheSet {
public:
    static constexpr size_t INVALID_WAY = std::numeric_limits<size_t>::max();

    explicit CacheSet(uint32_t ways) : lines_(ways) {}

    size_t find(uint64_t tag) const {
        return find(tag, 0, lines_.size());
    }

    size_t find(uint64_t tag, size_t way_begin, size_t way_end) const {
        for (size_t way = way_begin; way < way_end; ++way)
            if (lines_[way].valid && lines_[way].tag == tag) return way;
        return INVALID_WAY;
    }

    size_t pick_victim(ReplPolicy policy, std::mt19937_64& rng) const {
        return pick_victim(policy, rng, 0, lines_.size());
    }

    size_t pick_victim(
        ReplPolicy policy,
        std::mt19937_64& rng,
        size_t way_begin,
        size_t way_end
    ) const {
        for (size_t way = way_begin; way < way_end; ++way)
            if (!lines_[way].valid) return way;
        if (policy == ReplPolicy::RANDOM) {
            return way_begin + static_cast<size_t>(rng() % (way_end - way_begin));
        }

        size_t victim = way_begin;
        for (size_t way = way_begin + 1; way < way_end; ++way) {
            uint64_t cand = (policy == ReplPolicy::LRU) ? lines_[way].lru_counter : lines_[way].fifo_stamp;
            uint64_t best = (policy == ReplPolicy::LRU) ? lines_[victim].lru_counter : lines_[victim].fifo_stamp;
            if (cand < best) victim = way;
        }
        return static_cast<int>(victim);
    }

    CacheLine& at(size_t way) { return lines_[way]; }
    const CacheLine& at(size_t way) const { return lines_[way]; }
    size_t num_ways() const { return lines_.size(); }

private:
    std::vector<CacheLine> lines_;
};

// ---- The whole cache --------------------------------------------------------
class Cache {
public:
    explicit Cache(const CacheConfig& cfg)
        : cfg_(cfg),
          sets_(cfg.num_sets, CacheSet(cfg.associativity)),
          shadow_fa_(cfg.cache_size / cfg.line_size),
          rng_(42) {}

    bool access(
        uint64_t address,
        uint32_t size,
        bool is_write,
        uint32_t tensor_tag = 0,
        uint8_t core_id = 0
    ) {
        if (size == 0) {
            throw std::invalid_argument("Memory access size must be greater than zero.");
        }
        if (static_cast<uint64_t>(size - 1) >
            std::numeric_limits<uint64_t>::max() - address) {
            throw std::overflow_error("Memory access exceeds the 64-bit address space.");
        }

        uint64_t start_block = address >> cfg_.offset_bits;
        uint64_t last_address = address + static_cast<uint64_t>(size - 1);
        uint64_t end_block = last_address >> cfg_.offset_bits;

        if (end_block > start_block) {
            checked_increment(stats_.split_accesses);
        }

        checked_increment(stats_.total_requests);
        uint64_t remaining = last_address - address + 1;
        uint64_t line_offset = address & make_mask(cfg_.offset_bits);
        bool all_hit = true;
        for (uint64_t blk = start_block;; ++blk) {
            uint64_t line_addr = blk << cfg_.offset_bits;
            uint64_t bytes_in_line = cfg_.line_size - line_offset;
            uint64_t access_bytes = remaining < bytes_in_line ? remaining : bytes_in_line;
            const bool observe_prefetch = cfg_.stride_prefetch_enabled && !is_write &&
                !(cfg_.bypass_output && tensor_tag == TENSOR_TAG_OUTPUT);
            const uint64_t prefetch_issue_cycle = observe_prefetch
                ? checked_add(stats_.total_cycles, cfg_.hit_latency_cycles)
                : 0;
            bool hit = cfg_.bypass_output && tensor_tag == TENSOR_TAG_OUTPUT
                ? access_bypassed_line(is_write, access_bytes)
                : access_single_line(line_addr, is_write, tensor_tag);
            if (!hit) {
                all_hit = false;
            }
            if (observe_prefetch) {
                observe_stride(
                    line_addr >> cfg_.offset_bits, tensor_tag, core_id, prefetch_issue_cycle);
            }
            remaining -= access_bytes;
            line_offset = 0;
            if (blk == end_block) break;
        }
        if (all_hit) {
            checked_increment(stats_.request_hits);
        } else {
            checked_increment(stats_.request_misses);
        }
        return all_hit;
    }

    void flush() {
        bool wrote_back = false;
        for (auto& set : sets_) {
            for (size_t w = 0; w < set.num_ways(); ++w) {
                CacheLine& ln = set.at(w);
                if (ln.valid && ln.dirty) {
                    checked_increment(stats_.flushed_dirty_lines);
                    stats_.dram_bytes_written = checked_add(
                        stats_.dram_bytes_written, cfg_.line_size);
                    account_memory_stall(cfg_.line_size, 0);
                    ln.dirty = false;
                    wrote_back = true;
                }
            }
        }
        if (wrote_back) {
            account_memory_stall(0, cfg_.miss_penalty_cycles);
        }
    }

    const Stats& stats() const { return stats_; }

private:
    friend struct CacheTestAccess;

    struct StrideState {
        uint64_t previous_block = 0;
        int64_t stride = 0;
        uint32_t consistent_strides = 0;
        bool initialized = false;
    };

    void way_range_for_tensor(uint32_t tensor_tag, size_t& begin, size_t& end) const {
        begin = 0;
        end = cfg_.associativity;
        if (cfg_.split_tensor_buffers && tensor_tag == TENSOR_TAG_ACTIVATION) {
            end = cfg_.associativity - cfg_.resolved_weight_ways();
        } else if (cfg_.split_tensor_buffers && tensor_tag == TENSOR_TAG_WEIGHT) {
            begin = cfg_.associativity - cfg_.resolved_weight_ways();
        }
    }

    static bool compute_stride(uint64_t previous, uint64_t current, int64_t& stride) {
        if (current >= previous) {
            uint64_t difference = current - previous;
            if (difference > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            stride = static_cast<int64_t>(difference);
        } else {
            uint64_t difference = previous - current;
            if (difference > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            stride = -static_cast<int64_t>(difference);
        }
        return true;
    }

    bool prefetch_target(uint64_t block, int64_t stride, uint64_t& target) const {
        uint64_t magnitude = stride < 0
            ? static_cast<uint64_t>(-(stride + 1)) + 1
            : static_cast<uint64_t>(stride);
        if (magnitude == 0 || cfg_.prefetch_distance >
            std::numeric_limits<uint64_t>::max() / magnitude) {
            return false;
        }

        uint64_t distance = magnitude * cfg_.prefetch_distance;
        if (stride > 0) {
            if (distance > std::numeric_limits<uint64_t>::max() - block) return false;
            target = block + distance;
        } else {
            if (distance > block) return false;
            target = block - distance;
        }
        return target <= (std::numeric_limits<uint64_t>::max() >> cfg_.offset_bits);
    }

    void observe_stride(
        uint64_t block,
        uint32_t tensor_tag,
        uint8_t core_id,
        uint64_t issue_cycle
    ) {
        if (tensor_tag != TENSOR_TAG_ACTIVATION && tensor_tag != TENSOR_TAG_WEIGHT) return;

        uint64_t stream_key = (static_cast<uint64_t>(core_id) << 32) | tensor_tag;
        StrideState& state = stride_states_[stream_key];
        if (!state.initialized) {
            state.previous_block = block;
            state.initialized = true;
            return;
        }

        int64_t observed_stride = 0;
        if (!compute_stride(state.previous_block, block, observed_stride) || observed_stride == 0) {
            state.previous_block = block;
            state.stride = 0;
            state.consistent_strides = 0;
            return;
        }

        if (observed_stride == state.stride) {
            if (state.consistent_strides < 2) ++state.consistent_strides;
        } else {
            state.stride = observed_stride;
            state.consistent_strides = 1;
        }
        state.previous_block = block;

        uint64_t target_block = 0;
        if (state.consistent_strides >= 2 &&
            prefetch_target(block, state.stride, target_block)) {
            prefetch_block(target_block, tensor_tag, issue_cycle);
        }
    }

    void prefetch_block(uint64_t block, uint32_t tensor_tag, uint64_t issue_cycle) {
        uint64_t line_aligned_addr = block << cfg_.offset_bits;
        DecodedAddress d = decode(line_aligned_addr, cfg_);
        CacheSet& set = sets_[d.index];
        size_t way_begin = 0;
        size_t way_end = 0;
        way_range_for_tensor(tensor_tag, way_begin, way_end);
        if (set.find(d.tag, way_begin, way_end) != CacheSet::INVALID_WAY) return;

        size_t victim = set.pick_victim(cfg_.policy, rng_, way_begin, way_end);
        CacheLine& line = set.at(victim);
        uint64_t transfer_bytes = cfg_.line_size;
        if (line.valid) {
            if (line.dirty) {
                checked_increment(stats_.dirty_evictions);
                stats_.dram_bytes_written = checked_add(
                    stats_.dram_bytes_written, cfg_.line_size);
                transfer_bytes = checked_add(transfer_bytes, cfg_.line_size);
            } else {
                checked_increment(stats_.clean_evictions);
            }
        }

        checked_increment(clock_);
        checked_increment(stats_.prefetches_issued);
        stats_.dram_bytes_read = checked_add(stats_.dram_bytes_read, cfg_.line_size);
        const uint64_t transfer_end = reserve_dram_transfer(
            transfer_bytes, issue_cycle);
        line.ready_cycle = checked_add(transfer_end, cfg_.miss_penalty_cycles);
        line.tag = d.tag;
        line.valid = true;
        line.dirty = false;
        line.prefetched = true;
        line.lru_counter = clock_;
        line.fifo_stamp = clock_;
    }

    bool access_single_line(uint64_t line_aligned_addr, bool is_write, uint32_t tensor_tag) {
        checked_increment(clock_);
        checked_increment(stats_.line_accesses);
        stats_.total_cycles = checked_add(stats_.total_cycles, cfg_.hit_latency_cycles);

        DecodedAddress d = decode(line_aligned_addr, cfg_);
        CacheSet& set = sets_[d.index];
        size_t way_begin = 0;
        size_t way_end = 0;
        way_range_for_tensor(tensor_tag, way_begin, way_end);

        bool hit_in_fa = shadow_fa_.access(d.block_addr);
        bool first_time_seen = seen_blocks_.insert(d.block_addr).second;

        size_t way = set.find(d.tag, way_begin, way_end);

        // ---- HIT ----
        if (way != CacheSet::INVALID_WAY) {
            CacheLine& ln = set.at(way);
            ln.lru_counter = clock_;
            if (ln.prefetched) {
                checked_increment(stats_.prefetches_useful);
                if (stats_.total_cycles < ln.ready_cycle) {
                    const uint64_t lateness = ln.ready_cycle - stats_.total_cycles;
                    checked_increment(stats_.prefetch_late_uses);
                    stats_.prefetch_lateness_cycles = checked_add(
                        stats_.prefetch_lateness_cycles, lateness);
                    stats_.memory_stall_cycles = checked_add(
                        stats_.memory_stall_cycles, lateness);
                    stats_.total_cycles = checked_add(stats_.total_cycles, lateness);
                } else {
                    stats_.prefetch_lead_cycles = checked_add(
                        stats_.prefetch_lead_cycles,
                        stats_.total_cycles - ln.ready_cycle);
                }
                ln.prefetched = false;
                ln.ready_cycle = 0;
            }
            if (is_write) {
                ln.dirty = true;
                checked_increment(stats_.write_hits);
            } else {
                checked_increment(stats_.read_hits);
            }
            return true;
        }

        // ---- MISS ----
        if (is_write) checked_increment(stats_.write_misses);
        else checked_increment(stats_.read_misses);

        if (first_time_seen) {
            checked_increment(stats_.compulsory_misses);
        } else if (hit_in_fa) {
            checked_increment(stats_.conflict_misses);
        } else {
            checked_increment(stats_.capacity_misses);
        }

        size_t victim = set.pick_victim(cfg_.policy, rng_, way_begin, way_end);
        CacheLine& ln = set.at(victim);
        uint64_t transfer_bytes = cfg_.line_size;

        if (ln.valid) {
            if (ln.dirty) {
                checked_increment(stats_.dirty_evictions);
                stats_.dram_bytes_written = checked_add(
                    stats_.dram_bytes_written, cfg_.line_size);
                transfer_bytes = checked_add(transfer_bytes, cfg_.line_size);
            } else {
                checked_increment(stats_.clean_evictions);
            }
        }

        stats_.dram_bytes_read = checked_add(stats_.dram_bytes_read, cfg_.line_size);
        ln.tag = d.tag;
        ln.valid = true;
        ln.dirty = is_write;
        ln.prefetched = false;
        ln.ready_cycle = 0;
        ln.lru_counter = clock_;
        ln.fifo_stamp = clock_;
        account_memory_stall(transfer_bytes, cfg_.miss_penalty_cycles);
        return false;
    }

    bool access_bypassed_line(bool is_write, uint64_t access_bytes) {
        checked_increment(clock_);
        checked_increment(stats_.line_accesses);
        stats_.total_cycles = checked_add(stats_.total_cycles, cfg_.hit_latency_cycles);
        stats_.bypassed_bytes = checked_add(stats_.bypassed_bytes, access_bytes);
        checked_increment(stats_.bypass_misses);
        if (is_write) {
            checked_increment(stats_.write_misses);
            stats_.dram_bytes_written = checked_add(
                stats_.dram_bytes_written, access_bytes);
        } else {
            checked_increment(stats_.read_misses);
            stats_.dram_bytes_read = checked_add(stats_.dram_bytes_read, access_bytes);
        }
        account_memory_stall(access_bytes, cfg_.miss_penalty_cycles);
        return false;
    }

    static uint64_t checked_add(uint64_t value, uint64_t increment) {
        return cache_detail::checked_counter_add(value, increment);
    }

    static void checked_increment(uint64_t& value) {
        value = checked_add(value, 1);
    }

    uint64_t reserve_dram_transfer(uint64_t bytes, uint64_t request_cycle) {
        const uint64_t queue_start = dram_available_cycle_ > request_cycle
            ? dram_available_cycle_
            : request_cycle;
        const uint64_t bandwidth = cfg_.dram_bandwidth_bytes_per_cycle;
        const uint64_t transfer_cycles = bytes / bandwidth + (bytes % bandwidth != 0);
        const uint64_t transfer_end = checked_add(queue_start, transfer_cycles);
        dram_available_cycle_ = transfer_end;
        return transfer_end;
    }

    void account_memory_stall(uint64_t bytes, uint64_t latency_cycles) {
        const uint64_t request_cycle = stats_.total_cycles;
        const uint64_t transfer_end = reserve_dram_transfer(bytes, request_cycle);
        const uint64_t completion_cycle = checked_add(transfer_end, latency_cycles);

        stats_.memory_stall_cycles = checked_add(
            stats_.memory_stall_cycles, completion_cycle - request_cycle);
        stats_.total_cycles = completion_cycle;
    }

    CacheConfig cfg_;
    std::vector<CacheSet> sets_;
    ShadowFullyAssocLRU shadow_fa_;
    std::unordered_set<uint64_t> seen_blocks_;
    std::unordered_map<uint64_t, StrideState> stride_states_;
    std::mt19937_64 rng_;
    uint64_t clock_ = 0;
    uint64_t dram_available_cycle_ = 0;
    Stats stats_;
};

inline bool parse_uint64_argument(const char* value, uint64_t& result) {
    if (value == nullptr || *value == '\0') return false;
    for (const char* digit = value; *digit != '\0'; ++digit) {
        if (*digit < '0' || *digit > '9') return false;
    }

    try {
        result = std::stoull(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline uint64_t process_trace(
    std::istream& infile,
    Cache& cache,
    uint64_t dump_entries,
    std::ostream& diagnostics = std::cerr
) {
    constexpr size_t CHUNK_SIZE = 65536;
    std::vector<uint8_t> buffer(CHUNK_SIZE * sizeof(TraceEntry));
    uint64_t entries_seen = 0;
    const std::streamsize record_size = static_cast<std::streamsize>(sizeof(TraceEntry));
    const std::streamsize chunk_size = static_cast<std::streamsize>(buffer.size());

    while (true) {
        infile.read(reinterpret_cast<char*>(buffer.data()), chunk_size);
        const std::streamsize bytes_read = infile.gcount();

        if (infile.bad()) {
            throw std::runtime_error("I/O error while reading trace file.");
        }
        if (bytes_read % record_size != 0) {
            throw std::runtime_error("Trace file contains a truncated record.");
        }
        if (bytes_read == 0) {
            if (infile.eof()) break;
            throw std::runtime_error("Trace file read failed.");
        }

        const size_t num_entries = static_cast<size_t>(bytes_read / record_size);
        for (size_t i = 0; i < num_entries; ++i) {
            const TraceEntry entry = decode_trace_entry(
                buffer.data() + i * sizeof(TraceEntry));
            bool is_write = false;
            switch (entry.op) {
                case 0:
                case 'R':
                case 'r':
                    break;
                case 1:
                case 'W':
                case 'w':
                    is_write = true;
                    break;
                default:
                    throw std::runtime_error("Trace file contains an unknown opcode.");
            }

            if (entries_seen < dump_entries) {
                diagnostics << "[entry " << entries_seen << "] "
                            << (is_write ? "W" : "R")
                            << " addr=0x" << std::hex << entry.address << std::dec
                            << " size=" << entry.size
                            << " core=" << static_cast<int>(entry.core_id)
                            << " tag=" << entry.tensor_tag << "\n";
            }
            entries_seen = cache_detail::checked_counter_add(entries_seen, 1);
            cache.access(entry.address, entry.size, is_write, entry.tensor_tag, entry.core_id);
        }
    }
    return entries_seen;
}

#endif // CACHE_H
