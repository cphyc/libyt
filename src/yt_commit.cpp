#include "big_mpi.h"
#include "data_structure_oct.h"
#include "libyt.h"
#include "libyt_process_control.h"
#include "logging.h"
#include "timer.h"

#ifdef SUPPORT_VALGRIND
#include <valgrind/valgrind.h>
#endif

/**
 * \defgroup api_yt_commit libyt API: yt_commit
 * \fn int yt_commit()
 * \brief
 * Add local grids, append field list and particle list info to the libyt Python module.
 * \details
 * 1. **Patch-based AMR path** (default): Must call \ref yt_get_FieldsPtr (if num_fields>0),
 *    \ref yt_get_ParticlesPtr (if num_par_types>0), and \ref yt_get_GridsPtr.
 *    Calls DataStructureAmr to bind info, bind hierarchy, and bind local data to Python.
 * 2. **Oct-based AMR path** (when \ref yt_set_OctParameters has been called): Must call
 *    \ref yt_get_FieldsPtr, \ref yt_get_OctsPtr, and \ref yt_get_OctDataPtr.
 *    Calls DataStructureOct to bind oct hierarchy and data to Python. No global MPI gather.
 *
 * @return \ref YT_SUCCESS or \ref YT_FAIL
 */
int yt_commit() {
  SET_TIMER(__PRETTY_FUNCTION__);

  // check if libyt has been initialized
  if (!LibytProcessControl::Get().libyt_initialized_) {
    YT_ABORT("Please invoke yt_initialize() before calling %s()!\n", __FUNCTION__);
  }

  // check if YT parameters have been set
  if (!LibytProcessControl::Get().param_yt_set_) {
    YT_ABORT("Please invoke yt_set_Parameters() before calling %s()!\n", __FUNCTION__);
  }

  // Fields must always be set if there are any
  if (LibytProcessControl::Get().param_yt_.num_fields > 0 &&
      !LibytProcessControl::Get().get_fields_ptr_) {
    YT_ABORT("num_fields == %d, please invoke yt_get_FieldsPtr() before calling %s()!\n",
             LibytProcessControl::Get().param_yt_.num_fields,
             __FUNCTION__);
  }

  // ── Oct-based AMR path ────────────────────────────────────────────────────────────────
  if (LibytProcessControl::Get().oct_parameters_set_) {
    logging::LogInfo("Loading oct hierarchy and local data to libyt ...\n");

    if (LibytProcessControl::Get().param_yt_.num_par_types > 0) {
      logging::LogWarning(
          "Particles are not yet supported in the oct-based AMR path. "
          "num_par_types will be ignored.\n");
    }

    if (LibytProcessControl::Get().data_structure_oct_.GetParamOct().num_leaves_local > 0 &&
        !LibytProcessControl::Get().get_octs_ptr_) {
      YT_ABORT("num_leaves_local > 0, please invoke yt_get_OctsPtr() before calling %s()!\n",
               __FUNCTION__);
    }

    if (!LibytProcessControl::Get().get_oct_data_ptr_) {
      YT_ABORT("Please invoke yt_get_OctDataPtr() before calling %s()!\n", __FUNCTION__);
    }

    // Also bind the field/particle info via DataStructureAmr (re-uses existing logic for
    // field_list → libyt.param_yt["field_list"])
    DataStructureOutput status;
    status = LibytProcessControl::Get().data_structure_amr_.BindInfoToPython(
        "libyt.param_yt", LibytProcessControl::Get().py_param_yt_);
    if (status.status != DataStructureStatus::kDataStructureSuccess) {
      logging::LogError(status.error.c_str());
      YT_ABORT("Loading field info to libyt ... failed!\n");
    }

    status = LibytProcessControl::Get().data_structure_oct_.BindAllToPython();
    if (status.status == DataStructureStatus::kDataStructureSuccess) {
      logging::LogDebug("Loading oct hierarchy and data to libyt ... done!\n");
    } else {
      logging::LogError(status.error.c_str());
      YT_ABORT("Loading oct hierarchy and data to libyt ... failed!\n");
    }

    LibytProcessControl::Get().commit_grids_ = true;
    logging::LogInfo("Loading oct hierarchy and local data ... done.\n");
    return YT_SUCCESS;
  }

  // ── Patch-based AMR path (default) ───────────────────────────────────────────────────
  if (LibytProcessControl::Get().param_yt_.num_par_types > 0 &&
      !LibytProcessControl::Get().get_particles_ptr_) {
    YT_ABORT(
        "num_par_types == %d, please invoke yt_get_ParticlesPtr() before calling %s()!\n",
        LibytProcessControl::Get().param_yt_.num_par_types,
        __FUNCTION__);
  }

  if (LibytProcessControl::Get().param_yt_.num_grids_local > 0 &&
      !LibytProcessControl::Get().get_grids_ptr_) {
    YT_ABORT("Please invoke yt_get_GridsPtr() before calling %s()!\n", __FUNCTION__);
  }

  logging::LogInfo("Loading full hierarchy and local data to libyt ...\n");

  // Add field_list to libyt.param_yt['field_list'] dictionary
  DataStructureOutput status;
  status = LibytProcessControl::Get().data_structure_amr_.BindInfoToPython(
      "libyt.param_yt", LibytProcessControl::Get().py_param_yt_);
  if (status.status == DataStructureStatus::kDataStructureSuccess) {
    logging::LogDebug("Loading field/particle info to libyt ... done!\n");
  } else {
    logging::LogError(status.error.c_str());
    YT_ABORT("Loading field/particle info to libyt ... failed!\n");
  }

  int root_rank = 0;
  status =
      LibytProcessControl::Get().data_structure_amr_.BindAllHierarchyToPython(root_rank);
  if (status.status == DataStructureStatus::kDataStructureSuccess) {
    logging::LogDebug("Loading full hierarchy to libyt ... done!\n");
  } else {
    logging::LogError(status.error.c_str());
    YT_ABORT("Loading full hierarchy to libyt ... failed!\n");
  }

  status = LibytProcessControl::Get().data_structure_amr_.BindLocalDataToPython();
  if (status.status == DataStructureStatus::kDataStructureSuccess) {
    logging::LogDebug("Loading local data to libyt ... done!\n");
  } else {
    logging::LogError(status.error.c_str());
    YT_ABORT("Loading local data to libyt ... failed!\n");
  }

  // Free grids_local
  LibytProcessControl::Get().data_structure_amr_.CleanUpGridsLocal();

  // Above all works like charm
  LibytProcessControl::Get().commit_grids_ = true;
  logging::LogInfo("Loading full hierarchy and local data ... done.\n");

#ifdef SUPPORT_VALGRIND
  // Dump valgrind detailed snapshot (ApJS paper purpose)
  static int stamp = 0;
  char valgrind_cmd[100];
  snprintf(valgrind_cmd,
           100,
           "detailed_snapshot MPI%dAfterCommit%d",
           LibytProcessControl::Get().mpi_rank_,
           stamp);
  VALGRIND_MONITOR_COMMAND(valgrind_cmd);
  stamp = stamp + 1;
#endif

  return YT_SUCCESS;

}  // FUNCTION : yt_commit
