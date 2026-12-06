cmake_minimum_required(VERSION 3.23)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ZenTest VERSION 0.2.0 LANGUAGES C CXX)
    set(ZEN_ENGINE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "ZenEngine checkout")
    if(NOT EXISTS "${ZEN_ENGINE_SOURCE_DIR}/ZenSubproject.cmake")
        message(FATAL_ERROR "Set ZEN_ENGINE_SOURCE_DIR to a ZenEngine checkout")
    endif()
    include("${ZEN_ENGINE_SOURCE_DIR}/ZenSubproject.cmake")
endif()
set(ZEN_TEST_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT BUILD_TESTING)
    message(FATAL_ERROR "ZenTest requires BUILD_TESTING=ON")
endif()

# Shared repository virtual environment for Runner, SelfTests, and Playgrounds.
if(NOT Python3_EXECUTABLE AND NOT Python3_ROOT_DIR AND NOT DEFINED ENV{VIRTUAL_ENV})
    find_program(ZEN_TEST_VENV_PYTHON NAMES python3 python
        PATHS "${ZEN_ENGINE_SOURCE_DIR}/build/venv" PATH_SUFFIXES Scripts bin NO_DEFAULT_PATH NO_CACHE)
    if(ZEN_TEST_VENV_PYTHON)
        set(Python3_EXECUTABLE "${ZEN_TEST_VENV_PYTHON}")
    endif()
endif()
find_package(Python3 COMPONENTS Interpreter QUIET)

# Pillar 1B: RenderCore Unit & GPU Suites
add_subdirectory(RenderCore)

# Pillar 1C: Consolidated App, Platform, Editor, and UI Suites
add_subdirectory(AppEditor)

# Policy, Runner Self-Tests, and Pillar 2 Visual/Perf Playground CTest Integration
if(Python3_Interpreter_FOUND)
    add_test(NAME NoEngineExceptions
        COMMAND "${Python3_EXECUTABLE}" "${ZEN_ENGINE_SOURCE_DIR}/tools/check_no_exceptions.py")
    set_tests_properties(NoEngineExceptions PROPERTIES LABELS "unit;policy" TIMEOUT 30)

    add_test(NAME NormalizeLineEndings
        COMMAND "${Python3_EXECUTABLE}" "${ZEN_ENGINE_SOURCE_DIR}/tools/normalize_line_endings.py" --check)
    set_tests_properties(NormalizeLineEndings PROPERTIES LABELS "unit;policy" TIMEOUT 30)

    add_test(NAME ZenTestRunnerSelfTests
        COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/SelfTests" -p "test_*.py")
    set_tests_properties(ZenTestRunnerSelfTests PROPERTIES LABELS "unit" TIMEOUT 60)

    if(TARGET ZenApp)
        add_test(NAME ZenTestPlaygroundsVisual
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Runner/zen_test.py"
                    run --tier visual --playground all --oracle tier-b --exe "$<TARGET_FILE:ZenApp>")
        set_tests_properties(ZenTestPlaygroundsVisual PROPERTIES LABELS "visual" TIMEOUT 450)

        add_test(NAME ZenTestPlaygroundsPerf
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Runner/zen_test.py"
                    run --tier perf --playground PG08 --exe "$<TARGET_FILE:ZenApp>")
        set_tests_properties(ZenTestPlaygroundsPerf PROPERTIES LABELS "perf" TIMEOUT 300)
    endif()
endif()
