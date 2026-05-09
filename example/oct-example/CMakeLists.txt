if (NOT SERIAL_MODE)
  find_package(MPI REQUIRED)
endif ()

add_executable(oct-example oct_example.cpp)

if (NOT SERIAL_MODE)
  target_link_libraries(oct-example PUBLIC MPI::MPI_CXX)
endif ()
target_link_libraries(oct-example PUBLIC yt)
target_include_directories(oct-example PUBLIC "../../include")

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/inline_script.py
  ${CMAKE_CURRENT_BINARY_DIR}/inline_script.py COPYONLY
)
