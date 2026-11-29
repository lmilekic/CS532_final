if(NOT DEFINED CACHE_SIM OR NOT DEFINED TEST_OUTPUT_DIR)
    message(FATAL_ERROR "CACHE_SIM and TEST_OUTPUT_DIR must be provided")
endif()

function(run_cli output_name error_name result_name)
    execute_process(
        COMMAND "${CACHE_SIM}" ${ARGN}
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error)
    set(${output_name} "${output}" PARENT_SCOPE)
    set(${error_name} "${error}" PARENT_SCOPE)
    set(${result_name} "${result}" PARENT_SCOPE)
endfunction()

function(assert_success result error context)
    if(NOT "${result}" STREQUAL "0")
        message(FATAL_ERROR "${context} failed (${result}): ${error}")
    endif()
endfunction()

function(assert_json_boolean json key expected)
    string(JSON actual GET "${json}" "${key}")
    if(expected AND NOT actual)
        message(FATAL_ERROR "JSON field ${key}: expected true, got ${actual}")
    elseif(NOT expected AND actual)
        message(FATAL_ERROR "JSON field ${key}: expected ${expected}, got ${actual}")
    endif()
endfunction()

set(trace_path "${TEST_OUTPUT_DIR}/cli_write_trace.bin")
string(ASCII 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 write_record)
file(WRITE "${trace_path}" "${write_record}")

run_cli(json_without_flush error result
    --trace "${trace_path}" --size 512 --json)
assert_success("${result}" "${error}" "JSON output without flush")
assert_json_boolean("${json_without_flush}" flush_at_end false)
string(JSON bytes_written_without_flush GET "${json_without_flush}" dram_bytes_written)
string(JSON flushed_lines_without_flush GET "${json_without_flush}" flushed_dirty_lines)
if(NOT bytes_written_without_flush EQUAL 0 OR NOT flushed_lines_without_flush EQUAL 0)
    message(FATAL_ERROR "Dirty lines were unexpectedly flushed without --flush")
endif()

run_cli(json_with_flush error result
    --trace "${trace_path}" --size 512 --json --flush)
assert_success("${result}" "${error}" "JSON output with flush")
assert_json_boolean("${json_with_flush}" flush_at_end true)
string(JSON bytes_written_with_flush GET "${json_with_flush}" dram_bytes_written)
string(JSON flushed_lines_with_flush GET "${json_with_flush}" flushed_dirty_lines)
if(NOT bytes_written_with_flush EQUAL 320 OR NOT flushed_lines_with_flush EQUAL 5)
    message(FATAL_ERROR "Expected --flush to write five dirty cache lines")
endif()

run_cli(json_no_header error result
    --trace "${trace_path}" --size 512 --json --no-header)
assert_success("${result}" "${error}" "JSON output with --no-header")
assert_json_boolean("${json_no_header}" flush_at_end false)

run_cli(csv_output error result
    --trace "${trace_path}" --size 512 --csv)
assert_success("${result}" "${error}" "CSV output")
string(REPLACE "\r" "" csv_output "${csv_output}")
string(REPLACE "\n" ";" csv_lines "${csv_output}")
list(FILTER csv_lines EXCLUDE REGEX "^$")
list(LENGTH csv_lines csv_line_count)
if(NOT csv_line_count EQUAL 2)
    message(FATAL_ERROR "CSV output should contain a header and one data row")
endif()
list(GET csv_lines 0 csv_header)
list(GET csv_lines 1 csv_row)
string(REGEX MATCHALL "," header_commas "${csv_header}")
string(REGEX MATCHALL "," row_commas "${csv_row}")
list(LENGTH header_commas header_comma_count)
list(LENGTH row_commas row_comma_count)
if(NOT header_comma_count EQUAL row_comma_count)
    message(FATAL_ERROR "CSV header and row have different column counts")
endif()

run_cli(csv_without_header error result
    --trace "${trace_path}" --size 512 --csv --no-header)
assert_success("${result}" "${error}" "CSV output with --no-header")
string(REPLACE "\r" "" csv_without_header "${csv_without_header}")
string(REPLACE "\n" ";" csv_no_header_lines "${csv_without_header}")
list(FILTER csv_no_header_lines EXCLUDE REGEX "^$")
list(LENGTH csv_no_header_lines csv_no_header_line_count)
if(NOT csv_no_header_line_count EQUAL 1)
    message(FATAL_ERROR "--no-header should leave one CSV data row")
endif()

run_cli(text_output error result
    --trace "${trace_path}" --size 512
    --hit-latency 3 --miss-penalty 7 --dram-bandwidth 32
    --flush --prefetch-distance 2 --no-header)
assert_success("${result}" "${error}" "Text output")
foreach(expected
        "hit latency=3 cycles"
        "miss penalty=7 cycles"
        "DRAM bandwidth=32 B/cycle"
        "flush_at_end=yes"
        "Prefetch config: enabled=yes"
        "distance=2 lines")
    string(FIND "${text_output}" "${expected}" found_at)
    if(found_at EQUAL -1)
        message(FATAL_ERROR "Text output is missing '${expected}'")
    endif()
endforeach()

string(ASCII 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 partial_record)
set(partial_path "${TEST_OUTPUT_DIR}/cli_partial_trace.bin")
file(WRITE "${partial_path}" "${partial_record}")
run_cli(partial_output partial_error partial_result
    --trace "${partial_path}" --size 512 --json)
if("${partial_result}" STREQUAL "0" OR
   NOT "${partial_error}" MATCHES "truncated record")
    message(FATAL_ERROR "CLI did not reject a truncated trace record")
endif()

string(ASCII 1 1 1 1 1 1 1 1 127 1 1 1 1 1 1 1 invalid_opcode_record)
set(invalid_opcode_path "${TEST_OUTPUT_DIR}/cli_invalid_opcode_trace.bin")
file(WRITE "${invalid_opcode_path}" "${invalid_opcode_record}")
run_cli(invalid_opcode_output invalid_opcode_error invalid_opcode_result
    --trace "${invalid_opcode_path}" --size 512 --json)
if("${invalid_opcode_result}" STREQUAL "0" OR
   NOT "${invalid_opcode_error}" MATCHES "unknown opcode")
    message(FATAL_ERROR "CLI did not reject an unknown trace opcode")
endif()

string(ASCII 255 255 255 255 255 255 255 255 82 1 1 1 1 1 1 1
    overflowing_address_record)
set(overflowing_address_path "${TEST_OUTPUT_DIR}/cli_overflowing_address_trace.bin")
file(WRITE "${overflowing_address_path}" "${overflowing_address_record}")
run_cli(overflow_output overflow_error overflow_result
    --trace "${overflowing_address_path}" --size 512 --json)
if("${overflow_result}" STREQUAL "0" OR
   NOT "${overflow_error}" MATCHES "64-bit address space")
    message(FATAL_ERROR "CLI did not reject an overflowing address range")
endif()
