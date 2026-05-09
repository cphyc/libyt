#include "data_structure_oct.h"

#include <cfloat>
#include <string>

#include "dtype_utilities.h"
#include "logging.h"
#include "numpy_controller.h"
#include "yt_macro.h"

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  Constructor
//----------------------------------------------------------------------------------------
DataStructureOct::DataStructureOct()
    : param_oct_(),
      octs_local_(nullptr),
      data_ptr_(nullptr),
      data_dtype_(YT_DTYPE_UNKNOWN),
      field_list_(nullptr),
      num_fields_(0),
      check_data_(false) {}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  AllocateStorage
//
// Notes       :  1. Allocates octs_local_ array with num_leaves_local elements.
//                2. Stores param_oct_, num_fields_, check_data_.
//                3. Validates param_oct before allocating.
//----------------------------------------------------------------------------------------
DataStructureOutput DataStructureOct::AllocateStorage(const yt_param_oct& param_oct,
                                                      int num_fields, bool check_data) {
  param_oct_ = param_oct;
  num_fields_ = num_fields;
  check_data_ = check_data;

  if (check_data_) {
    DataStructureOutput status = CheckParamOct();
    if (status.status != DataStructureStatus::kDataStructureSuccess) {
      return status;
    }
  }

  if (octs_local_ != nullptr) {
    delete[] octs_local_;
    octs_local_ = nullptr;
  }

  if (param_oct_.num_leaves_local > 0) {
    octs_local_ = new yt_oct[param_oct_.num_leaves_local];
  }

  logging::LogDebug("DataStructureOct: allocated %d local leaf slots.\n",
                    param_oct_.num_leaves_local);

  return {DataStructureStatus::kDataStructureSuccess, ""};
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  SetFieldList
//
// Notes       :  1. Stores a non-owning pointer to the shared field list.
//----------------------------------------------------------------------------------------
void DataStructureOct::SetFieldList(yt_field* field_list, int num_fields) {
  field_list_ = field_list;
  num_fields_ = num_fields;
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  SetDataPtr
//
// Notes       :  1. Stores the DataArrayBlock pointer and its data type.
//                2. Does not take ownership — the simulation owns this buffer.
//----------------------------------------------------------------------------------------
void DataStructureOct::SetDataPtr(void* data_ptr, yt_dtype dtype) {
  data_ptr_ = data_ptr;
  data_dtype_ = dtype;
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  BindAllToPython
//
// Notes       :  1. Creates libyt.oct_grids (dict), libyt.oct_data (numpy array),
//                   and libyt.oct_field_list (dict) and attaches them to the libyt module.
//                2. "level" and "pos" arrays are new buffers owned by Python so they
//                   remain valid after octs_local_ is freed in CleanUp().
//                3. oct_data is a zero-copy strided view of the DataArrayBlock; Python
//                   does NOT own the buffer.
//----------------------------------------------------------------------------------------
DataStructureOutput DataStructureOct::BindAllToPython() {
  // Validate octs if requested
  if (check_data_) {
    DataStructureOutput status = CheckOctsLocal();
    if (status.status != DataStructureStatus::kDataStructureSuccess) {
      return status;
    }
  }

  // Import the libyt module
  PyObject* libyt_module = PyImport_ImportModule("libyt");
  if (libyt_module == nullptr) {
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::BindAllToPython: failed to import libyt module.\n"};
  }

  // ---- Build libyt.oct_grids -------------------------------------------------------

  int n_local = param_oct_.num_leaves_local;

  // "level": 1D int32 array of shape (n_leaves_local,)
  int* level_buf = new int[n_local];
  for (int i = 0; i < n_local; i++) {
    level_buf[i] = octs_local_[i].level;
  }
  npy_intp level_dims[1] = {(npy_intp)n_local};
  PyObject* py_level =
      numpy_controller::ArrayToNumPyArray(1, level_dims, YT_INT, level_buf,
                                          /*readonly=*/false, /*owned_by_python=*/true);

  // "pos": 2D float64 array of shape (n_leaves_local, 3)
  double* pos_buf = new double[n_local * 3];
  for (int i = 0; i < n_local; i++) {
    for (int d = 0; d < 3; d++) {
      pos_buf[i * 3 + d] = octs_local_[i].pos[d];
    }
  }
  npy_intp pos_dims[2] = {(npy_intp)n_local, 3};
  PyObject* py_pos =
      numpy_controller::ArrayToNumPyArray(2, pos_dims, YT_DOUBLE, pos_buf,
                                          /*readonly=*/false, /*owned_by_python=*/true);

  // "block_dimensions": Python tuple (N, M, L)
  PyObject* py_block_dims =
      PyTuple_Pack(3,
                   PyLong_FromLong(param_oct_.block_dimensions[0]),
                   PyLong_FromLong(param_oct_.block_dimensions[1]),
                   PyLong_FromLong(param_oct_.block_dimensions[2]));

  // "num_leaves_total": Python long
  PyObject* py_num_leaves_total = PyLong_FromLong((long)param_oct_.num_leaves_total);

  // "num_leaves_local": Python int (also a long in Python 3)
  PyObject* py_num_leaves_local = PyLong_FromLong((long)param_oct_.num_leaves_local);

  PyObject* oct_grids = PyDict_New();
  PyDict_SetItemString(oct_grids, "level", py_level);
  PyDict_SetItemString(oct_grids, "pos", py_pos);
  PyDict_SetItemString(oct_grids, "block_dimensions", py_block_dims);
  PyDict_SetItemString(oct_grids, "num_leaves_total", py_num_leaves_total);
  PyDict_SetItemString(oct_grids, "num_leaves_local", py_num_leaves_local);

  Py_DECREF(py_level);
  Py_DECREF(py_pos);
  Py_DECREF(py_block_dims);
  Py_DECREF(py_num_leaves_total);
  Py_DECREF(py_num_leaves_local);

  // ---- Build libyt.oct_data --------------------------------------------------------

  // Count fields that map into the DataArrayBlock (var_index >= 0)
  int n_oct_vars = 0;
  for (int i = 0; i < num_fields_; i++) {
    if (field_list_ != nullptr && field_list_[i].var_index >= 0) {
      n_oct_vars++;
    }
  }

  int NML = param_oct_.block_dimensions[0] * param_oct_.block_dimensions[1] *
            param_oct_.block_dimensions[2];

  PyObject* oct_data = nullptr;
  if (n_local > 0 && data_ptr_ != nullptr && n_oct_vars > 0 && NML > 0) {
    int itemsize = dtype_utilities::GetYtDtypeSize(data_dtype_);

    npy_intp dims[3]    = {(npy_intp)n_local, (npy_intp)n_oct_vars, (npy_intp)NML};
    npy_intp strides[3] = {(npy_intp)(n_oct_vars * NML * itemsize),
                            (npy_intp)(NML * itemsize),
                            (npy_intp)(itemsize)};

    // Route through numpy_controller so all NumPy C API calls happen in the single
    // translation unit that owns LIBYT_ARRAY_API (avoids uninitialized PyArray_API).
    oct_data = numpy_controller::StridedArrayFromData(3, dims, strides, data_dtype_, data_ptr_);
  }

  if (oct_data == nullptr) {
    // No local leaves, no data pointer, or no oct variables — expose as None
    oct_data = Py_None;
    Py_INCREF(oct_data);
  }

  // ---- Build libyt.oct_field_list --------------------------------------------------

  PyObject* oct_field_list = PyDict_New();
  if (field_list_ != nullptr) {
    for (int i = 0; i < num_fields_; i++) {
      if (field_list_[i].var_index >= 0 && field_list_[i].field_name != nullptr) {
        PyObject* py_var_index = PyLong_FromLong((long)field_list_[i].var_index);
        PyDict_SetItemString(oct_field_list, field_list_[i].field_name, py_var_index);
        Py_DECREF(py_var_index);
      }
    }
  }

  // ---- Attach to libyt module ------------------------------------------------------

  if (PyObject_SetAttrString(libyt_module, "oct_grids", oct_grids) != 0) {
    Py_DECREF(libyt_module);
    Py_DECREF(oct_grids);
    Py_DECREF(oct_data);
    Py_DECREF(oct_field_list);
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::BindAllToPython: failed to set libyt.oct_grids.\n"};
  }
  if (PyObject_SetAttrString(libyt_module, "oct_data", oct_data) != 0) {
    Py_DECREF(libyt_module);
    Py_DECREF(oct_grids);
    Py_DECREF(oct_data);
    Py_DECREF(oct_field_list);
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::BindAllToPython: failed to set libyt.oct_data.\n"};
  }
  if (PyObject_SetAttrString(libyt_module, "oct_field_list", oct_field_list) != 0) {
    Py_DECREF(libyt_module);
    Py_DECREF(oct_grids);
    Py_DECREF(oct_data);
    Py_DECREF(oct_field_list);
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::BindAllToPython: failed to set libyt.oct_field_list.\n"};
  }

  Py_DECREF(oct_grids);
  Py_DECREF(oct_data);
  Py_DECREF(oct_field_list);
  Py_DECREF(libyt_module);

  logging::LogDebug(
      "DataStructureOct::BindAllToPython: bound oct_grids, oct_data, oct_field_list "
      "to libyt module (n_local=%d, n_oct_vars=%d, NML=%d).\n",
      n_local, n_oct_vars, NML);

  return {DataStructureStatus::kDataStructureSuccess, ""};
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  CheckParamOct
//
// Notes       :  1. Validates that param_oct_ fields are in range.
//                2. Checks that every field with var_index >= 0 has var_index within
//                   [0, n_oct_vars).
//----------------------------------------------------------------------------------------
DataStructureOutput DataStructureOct::CheckParamOct() const {
  if (param_oct_.num_leaves_total < 0) {
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::CheckParamOct: num_leaves_total must be >= 0.\n"};
  }
  if (param_oct_.num_leaves_local < 0) {
    return {DataStructureStatus::kDataStructureFailed,
            "DataStructureOct::CheckParamOct: num_leaves_local must be >= 0.\n"};
  }
  for (int d = 0; d < 3; d++) {
    if (param_oct_.block_dimensions[d] <= 0) {
      return {DataStructureStatus::kDataStructureFailed,
              "DataStructureOct::CheckParamOct: block_dimensions[" + std::to_string(d) +
                  "] must be > 0.\n"};
    }
  }

  // Count oct vars and validate var_index values
  if (field_list_ != nullptr && num_fields_ > 0) {
    int n_oct_vars = 0;
    for (int i = 0; i < num_fields_; i++) {
      if (field_list_[i].var_index >= 0) {
        n_oct_vars++;
      }
    }
    for (int i = 0; i < num_fields_; i++) {
      if (field_list_[i].var_index >= n_oct_vars) {
        std::string fname =
            (field_list_[i].field_name != nullptr) ? field_list_[i].field_name : "?";
        return {DataStructureStatus::kDataStructureFailed,
                "DataStructureOct::CheckParamOct: field '" + fname +
                    "' has var_index=" + std::to_string(field_list_[i].var_index) +
                    " which is >= n_oct_vars=" + std::to_string(n_oct_vars) + ".\n"};
      }
    }
  }

  return {DataStructureStatus::kDataStructureSuccess, ""};
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  CheckOctsLocal
//
// Notes       :  1. Validates that every local leaf has a non-negative level and
//                   fully-defined position.
//----------------------------------------------------------------------------------------
DataStructureOutput DataStructureOct::CheckOctsLocal() const {
  for (int i = 0; i < param_oct_.num_leaves_local; i++) {
    if (octs_local_[i].level < 0) {
      return {DataStructureStatus::kDataStructureFailed,
              "DataStructureOct::CheckOctsLocal: octs_local_[" + std::to_string(i) +
                  "].level is negative (" + std::to_string(octs_local_[i].level) +
                  ").\n"};
    }
    for (int d = 0; d < 3; d++) {
      if (octs_local_[i].pos[d] == DBL_UNDEFINED) {
        return {DataStructureStatus::kDataStructureFailed,
                "DataStructureOct::CheckOctsLocal: octs_local_[" + std::to_string(i) +
                    "].pos[" + std::to_string(d) + "] has not been set.\n"};
      }
    }
  }
  return {DataStructureStatus::kDataStructureSuccess, ""};
}

//----------------------------------------------------------------------------------------
// Class         :  DataStructureOct
// Public Method :  CleanUp
//
// Notes       :  1. Frees octs_local_ (owned by this class).
//                2. Does NOT free data_ptr_ — owned by the simulation.
//----------------------------------------------------------------------------------------
void DataStructureOct::CleanUp() {
  delete[] octs_local_;
  octs_local_ = nullptr;
  data_ptr_ = nullptr;
  data_dtype_ = YT_DTYPE_UNKNOWN;
  field_list_ = nullptr;
  num_fields_ = 0;
}
