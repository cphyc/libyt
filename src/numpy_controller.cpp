#define LIBYT_INIT_NUMPY
#include "numpy_controller.h"

#include "dtype_utilities.h"

//-------------------------------------------------------------------------------------------------------
// Namespace     : numpy_controller
// Function name : InitializeNumPy
//
// Notes         :  1. Initialize NumPy API.
//                  2. Currently, this method is only for unit test.
//                     This is because NumPy API initialization only imports the api
//                     within a translation unit. Since we compile it to a libyt library
//                     and make unit test link to it, it is in separate translation unit,
//                     we need to have a public API to initialize NumPy API within libyt
//                     library itself.
//-------------------------------------------------------------------------------------------------------
NumPyStatus numpy_controller::InitializeNumPy() {
  if (PyArray_API == nullptr) {
    import_array1(NumPyStatus::kNumPyFailed);
  }
  return NumPyStatus::kNumPySuccess;
}

//-------------------------------------------------------------------------------------------------------
// Namespace     : numpy_controller
// Function name : ArrayToNumPyArray
//
// Notes         :  1. Create a NumPy array from existing pointer.
//                  2. Depending on the usage, we should Py_DECREF the returned object,
//                  once it is attached
//                     to something, say a dictionary.
//                  3. We assume it is C-contiguous.
//-------------------------------------------------------------------------------------------------------
PyObject* numpy_controller::ArrayToNumPyArray(int dim, npy_intp* npy_dim,
                                              yt_dtype data_dtype, void* data_ptr,
                                              bool readonly, bool owned_by_python) {
  int npy_dtype = dtype_utilities::YtDtype2NumPyDtype(data_dtype);
  PyObject* py_data = PyArray_SimpleNewFromData(dim, npy_dim, npy_dtype, data_ptr);

  if (readonly) {
    PyArray_CLEARFLAGS((PyArrayObject*)py_data, NPY_ARRAY_WRITEABLE);
  }

  if (owned_by_python) {
    PyArray_ENABLEFLAGS((PyArrayObject*)py_data, NPY_ARRAY_OWNDATA);
  }

  return py_data;
}

//-------------------------------------------------------------------------------------------------------
// Namespace     : numpy_controller
// Function name : StridedArrayFromData
//
// Notes         :  1. Create a non-owning, read-only numpy array with explicit strides.
//                  2. Suitable for wrapping DataArrayBlock (Dyablo oct path) where layout
//                     differs from C or Fortran contiguous.
//                  3. All NumPy C API calls are centralised here to avoid the
//                     PY_ARRAY_UNIQUE_SYMBOL issue in other translation units.
//-------------------------------------------------------------------------------------------------------
PyObject* numpy_controller::StridedArrayFromData(int nd, npy_intp* dims, npy_intp* strides,
                                                  yt_dtype dtype, void* data_ptr) {
  int npy_dtype = dtype_utilities::YtDtype2NumPyDtype(dtype);
  PyArray_Descr* descr = PyArray_DescrFromType(npy_dtype);
  if (descr == nullptr) {
    return nullptr;
  }
  // PyArray_NewFromDescr steals descr; flags=NPY_ARRAY_WRITEABLE is the minimum
  // required for a well-formed mutable array; we clear it immediately after.
  PyObject* arr = PyArray_NewFromDescr(&PyArray_Type, descr, nd, dims, strides,
                                       data_ptr, NPY_ARRAY_WRITEABLE, /*obj=*/nullptr);
  if (arr != nullptr) {
    PyArray_CLEARFLAGS((PyArrayObject*)arr, NPY_ARRAY_WRITEABLE);
    PyArray_CLEARFLAGS((PyArrayObject*)arr, NPY_ARRAY_OWNDATA);
  }
  return arr;
}

//-------------------------------------------------------------------------------------------------------
// Namespace     : numpy_controller
// Function name : GetNumPyArrayInfo
//
// Notes         :  1. Parse the numpy array info and return it.
//-------------------------------------------------------------------------------------------------------
NumPyArray numpy_controller::GetNumPyArrayInfo(PyObject* py_array) {
  PyArrayObject* py_array_obj = reinterpret_cast<PyArrayObject*>(py_array);
  NumPyArray array_info;
  array_info.ndim = PyArray_NDIM(py_array_obj);
  array_info.data_dims = PyArray_DIMS(py_array_obj);
  array_info.data_ptr = PyArray_DATA(py_array_obj);
  PyArray_Descr* py_array_info = PyArray_DESCR(py_array_obj);
  array_info.data_dtype = dtype_utilities::NumPyDtype2YtDtype(py_array_info->type_num);

  return array_info;
}
