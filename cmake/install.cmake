include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(data_dir ${CMAKE_INSTALL_DATADIR}/openphoria)
set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/openphoria)

set_target_properties(openphoria_static PROPERTIES EXPORT_NAME static)
install(TARGETS openphoria openphoria_static EXPORT openphoria INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES src/runtime/native/openphoria.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES assets/DEFAULT.GLB assets/RIGMAP.JSON DESTINATION ${data_dir})
install(FILES build/MODEL.BIN DESTINATION ${data_dir})

install(EXPORT openphoria NAMESPACE openphoria:: FILE openphoriaTargets.cmake DESTINATION ${config_dir})
configure_package_config_file(cmake/openphoriaConfig.cmake.in openphoriaConfig.cmake
  INSTALL_DESTINATION ${config_dir} PATH_VARS data_dir)
write_basic_package_version_file(openphoriaConfigVersion.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${PROJECT_BINARY_DIR}/openphoriaConfig.cmake ${PROJECT_BINARY_DIR}/openphoriaConfigVersion.cmake
  DESTINATION ${config_dir})

# What a C linker needs on top of the static library
list(TRANSFORM CMAKE_CXX_IMPLICIT_LINK_LIBRARIES PREPEND -l OUTPUT_VARIABLE cxx_libs)
list(FILTER cxx_libs INCLUDE REGEX "^-l(stdc\\+\\+|c\\+\\+|m)$")
list(REMOVE_DUPLICATES cxx_libs)
string(JOIN " " cxx_libs ${cxx_libs})
file(RELATIVE_PATH pc_prefix ${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig ${CMAKE_INSTALL_PREFIX})
string(REGEX REPLACE "/$" "" pc_prefix ${pc_prefix})
file(RELATIVE_PATH pc_libdir ${CMAKE_INSTALL_PREFIX} ${CMAKE_INSTALL_FULL_LIBDIR})
file(RELATIVE_PATH pc_includedir ${CMAKE_INSTALL_PREFIX} ${CMAKE_INSTALL_FULL_INCLUDEDIR})
file(RELATIVE_PATH pc_datadir ${CMAKE_INSTALL_PREFIX} ${CMAKE_INSTALL_FULL_DATADIR})
configure_file(cmake/openphoria.pc.in openphoria.pc @ONLY)
install(FILES ${PROJECT_BINARY_DIR}/openphoria.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
