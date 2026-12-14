# The editor must recover from a broken snapshot, then reuse the repaired one across processes.
execute_process(COMMAND "${FIXTURE}" "${TEST_DIR}" COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${TEST_DIR}/pipeline-cache.bin" "truncated")

foreach(mode IN ITEMS threaded inline)
    file(REMOVE "${TEST_DIR}/${mode}.ppm")
    execute_process(
        COMMAND "${EDITOR}" "--scene=${TEST_DIR}/scene.zenasset" "--settings-dir=${TEST_DIR}"
                --hidden --windowed --mode=pbr --frames=3 "--rhi=${mode}" "--capture-scene=${TEST_DIR}/${mode}.ppm"
        RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE errors)
    if(NOT status EQUAL 0 OR NOT EXISTS "${TEST_DIR}/${mode}.ppm")
        message(FATAL_ERROR "Editor failed to render in ${mode} mode. ${errors} ${log}")
    endif()
    if(mode STREQUAL "threaded" AND NOT log MATCHES "pipeline cache seed: 0 of [0-9]+ bytes accepted")
        message(FATAL_ERROR "Expected the backend to reject the truncated snapshot. ${log}")
    elseif(mode STREQUAL "inline" AND NOT log MATCHES "pipeline cache seed: [1-9][0-9]* of [0-9]+ bytes accepted")
        message(FATAL_ERROR "Expected the next editor to accept the saved pipeline cache. ${log}")
    endif()
endforeach()
