find_program(OPENPHORIA_NODE node)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE numpy_missing ERROR_QUIET)
endif()

# Builds tests/<name>_test.cpp (or the SOURCE given), linked to LIBS
function(op_test_exe name)
  cmake_parse_arguments(PARSE_ARGV 1 T "" "SOURCE" "LIBS")
  add_executable(${name} ${T_SOURCE})
  op_exact(${name})
  target_compile_options(${name} PRIVATE $<IF:$<BOOL:${MSVC}>,/UNDEBUG,-UNDEBUG>)  # keep assert()
  target_link_libraries(${name} PRIVATE ${T_LIBS})
endfunction()

# Runs a native test, then its JS twin. Both get ARGS; the JS side also gets the native stdout,
# as an argument (PASS text) or in a file (PASS file). Without node only the native half runs.
function(op_test_pair name)
  cmake_parse_arguments(PARSE_ARGV 1 T "" "EXE;JS;PASS" "ARGS")
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND}
    -DNODE=${OPENPHORIA_NODE} -DEXE=$<TARGET_FILE:${T_EXE}> -DJS=${PROJECT_SOURCE_DIR}/tests/${T_JS}
    -DPASS=${T_PASS} -DOUT=${PROJECT_BINARY_DIR}/${name}.stdout
    -P ${PROJECT_SOURCE_DIR}/cmake/run_pair.cmake -- ${T_ARGS})
  set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED: ")
endfunction()

op_test_exe(math_golden SOURCE tests/math_golden.cpp)
op_test_pair(math EXE math_golden JS math.test.mjs PASS text)

op_test_exe(rig_test SOURCE tests/rig_test.cpp LIBS openphoria_static)
if(Python3_FOUND AND NOT numpy_missing)
  set(variants ${PROJECT_BINARY_DIR}/rigs)
  add_test(NAME rig_variants COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/make_test_rigs.py ${variants})
  op_test_pair(rig EXE rig_test JS rig.test.mjs PASS file ARGS ${PROJECT_SOURCE_DIR}/assets ${variants})
  set_tests_properties(rig_variants PROPERTIES FIXTURES_SETUP rigs)
  set_tests_properties(rig PROPERTIES FIXTURES_REQUIRED rigs)
else()
  message(WARNING "The rig tests are skipped: they need python3 with numpy")
endif()

op_test_exe(model_test SOURCE tests/model_test.cpp)
op_test_pair(model EXE model_test JS model.test.mjs PASS text ARGS ${PROJECT_BINARY_DIR}/test_model.bin)

if(OP_CAN_TRAIN)
  add_executable(ppo_test tests/ppo_test.cpp)  # includes ppo.cpp, so it gets the same flags
  op_fast(ppo_test)
  target_link_libraries(ppo_test PRIVATE Threads::Threads)
  add_test(NAME ppo COMMAND ppo_test)
endif()

op_test_exe(runtime_test SOURCE tests/runtime_test.cpp LIBS openphoria_static)
op_test_pair(runtime EXE runtime_test JS runtime.test.mjs PASS file ARGS ${PROJECT_SOURCE_DIR})

op_test_exe(capi_test SOURCE tests/capi_test.c LIBS openphoria)
add_test(NAME capi COMMAND capi_test ${PROJECT_SOURCE_DIR})
if(WIN32)
  set_tests_properties(capi PROPERTIES
    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:openphoria>")
endif()
