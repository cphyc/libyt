#include <gtest/gtest.h>
#ifndef SERIAL_MODE
#include "comm_mpi.h"
#endif
#include <Python.h>

// Use the same NumPy API symbol table that libyt.so initializes.
// LIBYT_INIT_NUMPY sets PY_ARRAY_UNIQUE_SYMBOL to LIBYT_ARRAY_API;
// NO_IMPORT_ARRAY declares it as extern (libyt.so owns the table).
#define LIBYT_INIT_NUMPY
#define NO_IMPORT_ARRAY

#include <vector>

#include "data_structure_amr.h"
#include "data_structure_oct.h"
#include "numpy_controller.h"
#include "yt_type_field.h"
#include "yt_type_oct.h"

class OctPythonFixture : public testing::Test {
 private:
  int mpi_rank_ = 0;
  int mpi_size_ = 1;

  void SetUp() override {
#ifndef SERIAL_MODE
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size_);
    CommMpi::InitializeInfo(0);
#endif

    if (!Py_IsInitialized()) {
      Py_Initialize();
    }
    numpy_controller::InitializeNumPy();

    // Create a minimal libyt stub module so BindAllToPython can set attributes on it
    PyRun_SimpleString(
        "import sys; import types; libyt = types.ModuleType('libyt'); "
        "sys.modules['libyt'] = libyt");
  }

  void TearDown() override {}

 protected:
  int GetMpiRank() const { return mpi_rank_; }
  int GetMpiSize() const { return mpi_size_; }
};

TEST_F(OctPythonFixture, AllocateStorage_ValidParams) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 100;
  params.num_leaves_local = 10;
  params.block_dimensions[0] = 4;
  params.block_dimensions[1] = 4;
  params.block_dimensions[2] = 4;

  auto result = oct.AllocateStorage(params, 2, false);
  EXPECT_EQ(result.status, DataStructureStatus::kDataStructureSuccess);
  EXPECT_NE(oct.GetOctsLocal(), nullptr);
  oct.CleanUp();
}

TEST_F(OctPythonFixture, AllocateStorage_InvalidBlockDimensions) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 10;
  params.num_leaves_local = 5;
  params.block_dimensions[0] = -1;  // invalid
  params.block_dimensions[1] = 4;
  params.block_dimensions[2] = 4;

  auto result = oct.AllocateStorage(params, 0, true);
  EXPECT_NE(result.status, DataStructureStatus::kDataStructureSuccess);
}

TEST_F(OctPythonFixture, CheckOctsLocal_ValidLeaves) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 8;
  params.num_leaves_local = 2;
  params.block_dimensions[0] = 4;
  params.block_dimensions[1] = 4;
  params.block_dimensions[2] = 4;
  oct.AllocateStorage(params, 0, true);

  yt_oct* leaves = oct.GetOctsLocal();
  leaves[0].level = 0;
  leaves[0].pos[0] = 0.25;
  leaves[0].pos[1] = 0.25;
  leaves[0].pos[2] = 0.25;
  leaves[1].level = 1;
  leaves[1].pos[0] = 0.1;
  leaves[1].pos[1] = 0.2;
  leaves[1].pos[2] = 0.3;

  auto result = oct.CheckOctsLocal();
  EXPECT_EQ(result.status, DataStructureStatus::kDataStructureSuccess);
  oct.CleanUp();
}

TEST_F(OctPythonFixture, CheckOctsLocal_InvalidLevel) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 4;
  params.num_leaves_local = 1;
  params.block_dimensions[0] = 2;
  params.block_dimensions[1] = 2;
  params.block_dimensions[2] = 2;
  oct.AllocateStorage(params, 0, true);

  // Don't fill octs_local — level stays at INT_UNDEFINED
  auto result = oct.CheckOctsLocal();
  EXPECT_NE(result.status, DataStructureStatus::kDataStructureSuccess);
  oct.CleanUp();
}

TEST_F(OctPythonFixture, BindAllToPython_CorrectStrides) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 2;
  params.num_leaves_local = 2;
  params.block_dimensions[0] = 2;
  params.block_dimensions[1] = 2;
  params.block_dimensions[2] = 2;  // NML = 8

  int n_vars = 2;
  int NML = 8;
  // memory layout: data[cell + var*NML + leaf*n_vars*NML]
  std::vector<double> data_block(n_vars * NML * params.num_leaves_local);
  for (int leaf = 0; leaf < params.num_leaves_local; leaf++) {
    for (int var = 0; var < n_vars; var++) {
      for (int cell = 0; cell < NML; cell++) {
        data_block[cell + var * NML + leaf * n_vars * NML] =
            cell + var * 10.0 + leaf * 100.0;
      }
    }
  }

  yt_field field_list[2];
  field_list[0].field_name = "density";
  field_list[0].var_index = 0;
  field_list[1].field_name = "pressure";
  field_list[1].var_index = 1;

  oct.AllocateStorage(params, 2, false);
  oct.SetFieldList(field_list, 2);
  oct.SetDataPtr(data_block.data(), YT_DOUBLE);

  yt_oct* leaves = oct.GetOctsLocal();
  leaves[0].level = 0;
  leaves[0].pos[0] = 0.25;
  leaves[0].pos[1] = 0.25;
  leaves[0].pos[2] = 0.25;
  leaves[1].level = 1;
  leaves[1].pos[0] = 0.75;
  leaves[1].pos[1] = 0.25;
  leaves[1].pos[2] = 0.25;

  auto result = oct.BindAllToPython();
  ASSERT_EQ(result.status, DataStructureStatus::kDataStructureSuccess) << result.error;

  PyObject* libyt = PyImport_ImportModule("libyt");
  ASSERT_NE(libyt, nullptr);
  PyObject* oct_data = PyObject_GetAttrString(libyt, "oct_data");
  ASSERT_NE(oct_data, nullptr);

  PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(oct_data);
  EXPECT_EQ(PyArray_NDIM(arr), 3);
  EXPECT_EQ(PyArray_DIM(arr, 0), params.num_leaves_local);
  EXPECT_EQ(PyArray_DIM(arr, 1), n_vars);
  EXPECT_EQ(PyArray_DIM(arr, 2), NML);

  // Verify strides for C-order (row-major): (n_vars*NML*8, NML*8, 8) for double
  npy_intp expected_stride_0 = n_vars * NML * sizeof(double);
  npy_intp expected_stride_1 = NML * sizeof(double);
  npy_intp expected_stride_2 = sizeof(double);
  EXPECT_EQ(PyArray_STRIDE(arr, 0), expected_stride_0);
  EXPECT_EQ(PyArray_STRIDE(arr, 1), expected_stride_1);
  EXPECT_EQ(PyArray_STRIDE(arr, 2), expected_stride_2);

  // arr[1, 0, 2] = leaf=1, var=0, cell=2: 2 + 0*10 + 1*100 = 102.0
  double val = *reinterpret_cast<double*>(PyArray_GETPTR3(arr, 1, 0, 2));
  EXPECT_DOUBLE_EQ(val, 102.0);

  Py_DECREF(oct_data);
  Py_DECREF(libyt);
  oct.CleanUp();
}

TEST_F(OctPythonFixture, BindAllToPython_OctGridsMetadata) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 10;
  params.num_leaves_local = 1;
  params.block_dimensions[0] = 4;
  params.block_dimensions[1] = 2;
  params.block_dimensions[2] = 3;

  std::vector<double> data(4 * 2 * 3, 0.0);  // NML=24, 0 vars

  oct.AllocateStorage(params, 0, false);
  oct.SetDataPtr(data.data(), YT_DOUBLE);

  yt_oct* leaves = oct.GetOctsLocal();
  leaves[0].level = 2;
  leaves[0].pos[0] = 0.1;
  leaves[0].pos[1] = 0.2;
  leaves[0].pos[2] = 0.3;

  auto result = oct.BindAllToPython();
  ASSERT_EQ(result.status, DataStructureStatus::kDataStructureSuccess) << result.error;

  PyObject* libyt = PyImport_ImportModule("libyt");
  ASSERT_NE(libyt, nullptr);
  PyObject* oct_grids = PyObject_GetAttrString(libyt, "oct_grids");
  ASSERT_NE(oct_grids, nullptr);

  // Check "level" array
  PyObject* level_arr = PyDict_GetItemString(oct_grids, "level");
  ASSERT_NE(level_arr, nullptr);
  EXPECT_EQ(PyArray_DIM(reinterpret_cast<PyArrayObject*>(level_arr), 0), 1);
  int level_val =
      *static_cast<int*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(level_arr)));
  EXPECT_EQ(level_val, 2);

  // Check "num_leaves_total"
  PyObject* nltotal = PyDict_GetItemString(oct_grids, "num_leaves_total");
  ASSERT_NE(nltotal, nullptr);
  EXPECT_EQ(PyLong_AsLong(nltotal), 10L);

  Py_DECREF(oct_grids);
  Py_DECREF(libyt);
  oct.CleanUp();
}

TEST_F(OctPythonFixture, CleanUp_ResetsState) {
  DataStructureOct oct;
  yt_param_oct params;
  params.num_leaves_total = 4;
  params.num_leaves_local = 2;
  params.block_dimensions[0] = 2;
  params.block_dimensions[1] = 2;
  params.block_dimensions[2] = 2;
  oct.AllocateStorage(params, 0, false);
  EXPECT_NE(oct.GetOctsLocal(), nullptr);
  oct.CleanUp();
  EXPECT_EQ(oct.GetOctsLocal(), nullptr);
}
