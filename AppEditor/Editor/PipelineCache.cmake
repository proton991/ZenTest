# The editor must recover from a broken snapshot, then reuse the repaired one across processes.
execute_process(COMMAND "${FIXTURE}" "${TEST_DIR}" COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${TEST_DIR}/pipeline-cache.bin" "truncated")

file(REMOVE "${TEST_DIR}/pipeline-records.bin")
foreach(run IN ITEMS first reuse inline)
    set(mode threaded)
    if(run STREQUAL "inline")
        set(mode inline)
    endif()
    file(REMOVE "${TEST_DIR}/${mode}.ppm")
    execute_process(
        COMMAND "${EDITOR}" "--scene=${TEST_DIR}/scene.zenasset" "--settings-dir=${TEST_DIR}"
                --pipeline-learn --hidden --windowed --mode=pbr --frames=3 "--rhi=${mode}" "--capture-scene=${TEST_DIR}/${mode}.ppm"
        RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE errors)
    if(NOT status EQUAL 0 OR NOT EXISTS "${TEST_DIR}/${mode}.ppm")
        message(FATAL_ERROR "Editor failed to render in ${mode} mode. ${errors} ${log}")
    endif()
    if(run STREQUAL "first" AND NOT log MATCHES "pipeline cache seed: 0 of [0-9]+ bytes accepted")
        message(FATAL_ERROR "Expected the backend to reject the truncated snapshot. ${log}")
    elseif(run STREQUAL "reuse" AND NOT log MATCHES "Pipeline records status=0 resolved=[1-9]")
        message(FATAL_ERROR "Expected compatible records from the previous process. ${log}")
    elseif(NOT run STREQUAL "first" AND NOT log MATCHES "pipeline cache seed: [1-9][0-9]* of [0-9]+ bytes accepted")
        message(FATAL_ERROR "Expected the next editor to accept the saved pipeline cache. ${log}")
    endif()
endforeach()
