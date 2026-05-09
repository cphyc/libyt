#ifndef LIBYT_PROJECT_INCLUDE_DATA_STRUCTURE_OCT_H_
#define LIBYT_PROJECT_INCLUDE_DATA_STRUCTURE_OCT_H_

#include <Python.h>

#include <string>

#include "data_structure_amr.h"
#include "yt_type.h"

//-------------------------------------------------------------------------------------------------------
// Class       :  DataStructureOct
// Description :  Manages the oct-based (block-structured) AMR data path for a single
//                MPI rank. Each rank works entirely with its own local leaves — no MPI
//                gather is performed.
//
// Notes       :  1. octs_local_ is allocated here and owned by this class.
//                2. data_ptr_ points to a DataArrayBlock owned by the simulation — NOT
//                   freed by this class.
//                3. field_list_ is a non-owning pointer from the shared AMR field list.
//-------------------------------------------------------------------------------------------------------
class DataStructureOct {
 private:
  yt_param_oct param_oct_;  // block shape + leaf counts
  yt_oct*      octs_local_; // local leaf metadata array (owned, allocated here)
  void*        data_ptr_;   // DataArrayBlock raw pointer (NOT owned — simulation owns)
  yt_dtype     data_dtype_; // dtype of DataArrayBlock elements
  yt_field*    field_list_; // pointer to field descriptors (NOT owned — from process control)
  int          num_fields_; // length of field_list_
  bool         check_data_; // whether to validate input

 public:
  DataStructureOct();

  // AllocateStorage: allocates octs_local_ array, stores param_oct_
  DataStructureOutput AllocateStorage(const yt_param_oct& param_oct, int num_fields,
                                      bool check_data);

  // SetFieldList: stores (non-owning) pointer to field list
  void SetFieldList(yt_field* field_list, int num_fields);

  // SetDataPtr: stores the DataArrayBlock pointer and its dtype
  void SetDataPtr(void* data_ptr, yt_dtype dtype);

  // GetOctsLocal: returns the octs_local_ array for the caller to fill in
  yt_oct* GetOctsLocal() const { return octs_local_; }

  // BindAllToPython: creates libyt.oct_grids, libyt.oct_data, libyt.oct_field_list.
  //
  // libyt.oct_grids is a Python dict with keys:
  //   "level"            — int32 array of shape (n_leaves_local,)
  //   "pos"              — float64 array of shape (n_leaves_local, 3)
  //   "block_dimensions" — tuple (N, M, L)
  //   "num_leaves_total" — Python long
  //   "num_leaves_local" — Python int
  //
  // libyt.oct_data is a strided numpy array of shape (n_leaves_local, n_oct_vars, NML)
  //   providing a zero-copy view into the DataArrayBlock.
  //
  // libyt.oct_field_list is a Python dict mapping field_name -> var_index for all
  //   fields where var_index >= 0.
  DataStructureOutput BindAllToPython();

  // Validation helpers
  DataStructureOutput CheckParamOct() const;
  DataStructureOutput CheckOctsLocal() const;

  // CleanUp: frees octs_local_ (does NOT free data_ptr_ — not owned)
  void CleanUp();

  // Getters
  const yt_param_oct& GetParamOct() const { return param_oct_; }
  int GetNumFields() const { return num_fields_; }
};

#endif  // LIBYT_PROJECT_INCLUDE_DATA_STRUCTURE_OCT_H_
