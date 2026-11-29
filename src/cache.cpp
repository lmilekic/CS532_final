#include "cache.h"
#include <exception>
#include <stdexcept>

// ---- Output Formatters ------------------------------------------------------
inline void print_results(const CacheConfig& cfg, const Stats& s) {
    if (cfg.out_fmt == OutputFormat::JSON) {
        std::cout << std::fixed << std::setprecision(6)
                  << "{\n"
                  << "  \"trace\": \"" << json_escape(cfg.trace_path) << "\",\n"
                  << "  \"cache_size\": " << cfg.cache_size << ",\n"
                  << "  \"line_size\": " << cfg.line_size << ",\n"
                  << "  \"associativity\": " << cfg.associativity << ",\n"
                  << "  \"num_sets\": " << cfg.num_sets << ",\n"
                  << "  \"policy\": \"" << cfg.policy_name() << "\",\n"
                  << "  \"total_requests\": " << s.total_requests << ",\n"
                  << "  \"request_hits\": " << s.request_hits << ",\n"
                  << "  \"request_misses\": " << s.request_misses << ",\n"
                  << "  \"line_accesses\": " << s.line_accesses << ",\n"
                  << "  \"split_accesses\": " << s.split_accesses << ",\n"
                  << "  \"read_hits\": " << s.read_hits << ",\n"
                  << "  \"write_hits\": " << s.write_hits << ",\n"
                  << "  \"read_misses\": " << s.read_misses << ",\n"
                  << "  \"write_misses\": " << s.write_misses << ",\n"
                  << "  \"line_hit_rate\": " << s.line_hit_rate() << ",\n"
                  << "  \"compulsory_misses\": " << s.compulsory_misses << ",\n"
                  << "  \"conflict_misses\": " << s.conflict_misses << ",\n"
                  << "  \"capacity_misses\": " << s.capacity_misses << ",\n"
                  << "  \"clean_evictions\": " << s.clean_evictions << ",\n"
                  << "  \"dirty_evictions\": " << s.dirty_evictions << ",\n"
                  << "  \"flushed_dirty_lines\": " << s.flushed_dirty_lines << ",\n"
                  << "  \"dram_bytes_read\": " << s.dram_bytes_read << ",\n"
                  << "  \"dram_bytes_written\": " << s.dram_bytes_written << ",\n"
                  << "  \"total_cycles\": " << s.total_cycles << ",\n"
                  << "  \"memory_stall_cycles\": " << s.memory_stall_cycles << "\n"
                  << "}\n";
    } else if (cfg.out_fmt == OutputFormat::CSV) {
        if (cfg.csv_header) {
            std::cout << "trace,cache_size,line_size,associativity,num_sets,policy,"
                      << "total_requests,request_hits,request_misses,line_accesses,split_accesses,"
                      << "read_hits,write_hits,read_misses,write_misses,line_hit_rate,"
                      << "compulsory_misses,conflict_misses,capacity_misses,"
                      << "clean_evictions,dirty_evictions,flushed_dirty_lines,"
                      << "dram_bytes_read,dram_bytes_written,total_cycles,memory_stall_cycles\n";
        }
        std::cout << std::fixed << std::setprecision(6)
                  << csv_escape(cfg.trace_path) << "," << cfg.cache_size << "," << cfg.line_size << ","
                  << cfg.associativity << "," << cfg.num_sets << "," << cfg.policy_name() << ","
                  << s.total_requests << "," << s.request_hits << "," << s.request_misses << ","
                  << s.line_accesses << "," << s.split_accesses << ","
                  << s.read_hits << "," << s.write_hits << "," << s.read_misses << ","
                  << s.write_misses << "," << s.line_hit_rate() << ","
                  << s.compulsory_misses << "," << s.conflict_misses << "," << s.capacity_misses << ","
                  << s.clean_evictions << "," << s.dirty_evictions << "," << s.flushed_dirty_lines << ","
                  << s.dram_bytes_read << "," << s.dram_bytes_written << ","
                  << s.total_cycles << "," << s.memory_stall_cycles << "\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "Config: " << cfg.cache_size << "B, " << cfg.line_size << "B line, "
                  << cfg.associativity << "-way (" << cfg.num_sets << " sets), " << cfg.policy_name() << "\n"
                  << "Requests: " << s.total_requests << " (line accesses: " << s.line_accesses
                  << ", splits: " << s.split_accesses << ", request hits: " << s.request_hits
                  << ", request misses: " << s.request_misses << ")\n"
                  << "Line hits: " << (s.read_hits + s.write_hits) << " ("
                  << (s.line_hit_rate() * 100.0) << "%)"
                  << " [read=" << s.read_hits << ", write=" << s.write_hits << "]\n"
                  << "Line misses: " << (s.read_misses + s.write_misses)
                  << " [read=" << s.read_misses << ", write=" << s.write_misses << "]\n"
                  << "3C Breakdown: compulsory=" << s.compulsory_misses
                  << ", conflict=" << s.conflict_misses
                  << ", capacity=" << s.capacity_misses << "\n"
                  << "Evictions: clean=" << s.clean_evictions
                  << ", dirty=" << s.dirty_evictions
                  << ", end-flushed=" << s.flushed_dirty_lines << "\n"
                  << "DRAM Traffic: read=" << s.dram_bytes_read << " B"
                  << ", written=" << s.dram_bytes_written << " B\n"
                  << "Timing: total=" << s.total_cycles << " cycles"
                  << ", memory stall=" << s.memory_stall_cycles << " cycles\n";
    }
}

// ---- CLI Parsing ------------------------------------------------------------
inline void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --trace <file.bin> [options]\n"
              << "Options:\n"
              << "  --trace <path>       Path to 16-byte binary trace file (required)\n"
              << "  --size <bytes>       Total cache size in bytes (default: 32768)\n"
              << "  --line <bytes>       Cache line size in bytes (default: 64)\n"
              << "  --assoc <ways>       Set associativity (default: 8)\n"
              << "  --hit-latency <cycles>    Cache hit latency (default: 1)\n"
              << "  --miss-penalty <cycles>   DRAM miss latency (default: 100)\n"
              << "  --dram-bandwidth <B/cycle> DRAM bandwidth cap (default: 16)\n"
              << "  --policy <name>      Replacement policy: lru | fifo | random (default: lru)\n"
              << "  --flush              Flush remaining dirty lines to DRAM at end of simulation\n"
              << "  --json               Output stats in JSON format\n"
              << "  --csv                Output stats in CSV format\n"
              << "  --no-header          Omit CSV header row\n"
              << "  --dump <N>           Print first N decoded trace entries to stderr for verification\n"
              << "  --help               Show this help message\n";
}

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

inline bool parse_args(int argc, char* argv[], CacheConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--trace" && i + 1 < argc) {
            cfg.trace_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            try {
                cfg.cache_size = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "Error: Invalid cache size '" << argv[i] << "'\n";
                return false;
            }
        } else if (arg == "--line" && i + 1 < argc) {
            try {
                cfg.line_size = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "Error: Invalid line size '" << argv[i] << "'\n";
                return false;
            }
        } else if (arg == "--assoc" && i + 1 < argc) {
            try {
                uint64_t assoc = std::stoull(argv[++i]);
                if (assoc == 0 || assoc > std::numeric_limits<uint32_t>::max()) throw std::out_of_range("associativity");
                cfg.associativity = static_cast<uint32_t>(assoc);
            } catch (const std::exception&) {
                std::cerr << "Error: Invalid associativity '" << argv[i] << "'\n";
                return false;
            }
        } else if (arg == "--hit-latency" && i + 1 < argc) {
            if (!parse_uint64_argument(argv[++i], cfg.hit_latency_cycles) ||
                cfg.hit_latency_cycles == 0) {
                std::cerr << "Error: Hit latency must be a positive integer.\n";
                return false;
            }
        } else if (arg == "--miss-penalty" && i + 1 < argc) {
            if (!parse_uint64_argument(argv[++i], cfg.miss_penalty_cycles)) {
                std::cerr << "Error: Miss penalty must be a non-negative integer.\n";
                return false;
            }
        } else if (arg == "--dram-bandwidth" && i + 1 < argc) {
            if (!parse_uint64_argument(argv[++i], cfg.dram_bandwidth_bytes_per_cycle) ||
                cfg.dram_bandwidth_bytes_per_cycle == 0) {
                std::cerr << "Error: DRAM bandwidth must be a positive integer in bytes/cycle.\n";
                return false;
            }
        } else if (arg == "--policy" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "lru" || p == "LRU") cfg.policy = ReplPolicy::LRU;
            else if (p == "fifo" || p == "FIFO") cfg.policy = ReplPolicy::FIFO;
            else if (p == "random" || p == "RANDOM") cfg.policy = ReplPolicy::RANDOM;
            else {
                std::cerr << "Error: Unknown replacement policy '" << p << "'\n";
                return false;
            }
        } else if (arg == "--flush") {
            cfg.flush_at_end = true;
        } else if (arg == "--json") {
            cfg.out_fmt = OutputFormat::JSON;
        } else if (arg == "--csv") {
            cfg.out_fmt = OutputFormat::CSV;
        } else if (arg == "--no-header") {
            cfg.csv_header = false;
        } else if (arg == "--dump" && i + 1 < argc) {
            try {
                cfg.dump_entries = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "Error: Invalid dump count '" << argv[i] << "'\n";
                return false;
            }
        } else {
            std::cerr << "Error: Unknown or incomplete argument '" << arg << "'\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

int main(int argc, char* argv[]) {
    CacheConfig cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    if (cfg.trace_path.empty()) {
        std::cerr << "Error: --trace <file.bin> is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    if (!cfg.finalize()) {
        std::cerr << "Error: Invalid cache geometry or timing configuration.\n";
        return 1;
    }

    std::ifstream infile(cfg.trace_path, std::ios::binary);
    if (!infile) {
        std::cerr << "Error: Could not open trace file '" << cfg.trace_path << "'\n";
        return 1;
    }

    Cache cache(cfg);

    constexpr size_t CHUNK_SIZE = 65536;
    std::vector<TraceEntry> buffer(CHUNK_SIZE);
    uint64_t entries_seen = 0;

    try {
        while (infile) {
            infile.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(TraceEntry));
            std::streamsize bytes_read = infile.gcount();
            size_t num_entries = static_cast<size_t>(bytes_read) / sizeof(TraceEntry);

            for (size_t i = 0; i < num_entries; ++i) {
                const TraceEntry& entry = buffer[i];
                bool is_write = (entry.op == 1 || entry.op == 'W' || entry.op == 'w');

                if (entries_seen < cfg.dump_entries) {
                    std::cerr << "[entry " << entries_seen << "] "
                              << (is_write ? "W" : "R")
                              << " addr=0x" << std::hex << entry.address << std::dec
                              << " size=" << entry.size
                              << " core=" << static_cast<int>(entry.core_id)
                              << " tag=" << entry.tensor_tag << "\n";
                }
                ++entries_seen;

                cache.access(entry.address, entry.size, is_write);
            }
        }

        if (cfg.flush_at_end) {
            cache.flush();
        }
    } catch (const std::overflow_error& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }

    print_results(cfg, cache.stats());
    return 0;
}
