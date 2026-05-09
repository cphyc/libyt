#include "libyt.h"
#include "libyt_process_control.h"
#include "logging.h"
#include "timer.h"

/**
 * \defgroup api_yt_set_OctParameters libyt API: yt_set_OctParameters
 * \fn int yt_set_OctParameters(yt_param_oct* param_oct)
 * \brief Set parameters for the oct-based (block-structured) AMR data path and
 *        allocate storage for the local leaf metadata array.
 * \details
 * 1. Must be called after \ref yt_set_Parameters.
 * 2. Allocates an internal array of \ref yt_oct of length param_oct->num_leaves_local.
 * 3. Use \ref yt_get_OctsPtr to get a pointer to that array, fill it in, then call
 *    \ref yt_commit.
 *
 * @param param_oct[in] Oct-based AMR topology parameters
 * @return \ref YT_SUCCESS or \ref YT_FAIL
 */
int yt_set_OctParameters(yt_param_oct* param_oct) {
  SET_TIMER(__PRETTY_FUNCTION__);

  // check if libyt has been initialized
  if (!LibytProcessControl::Get().libyt_initialized_) {
    YT_ABORT("Please invoke yt_initialize() before calling %s()!\n", __FUNCTION__);
  }

  // yt_set_Parameters must be called first (num_fields is retrieved from there)
  if (!LibytProcessControl::Get().param_yt_set_) {
    YT_ABORT("Please invoke yt_set_Parameters() before calling %s()!\n", __FUNCTION__);
  }

  // Prevent double-call
  if (LibytProcessControl::Get().oct_parameters_set_) {
    YT_ABORT("%s() has already been called this iteration. "
             "Call yt_free() before calling it again.\n",
             __FUNCTION__);
  }

  if (param_oct == nullptr) {
    YT_ABORT("param_oct pointer must not be NULL!\n");
  }

  logging::LogInfo("Setting oct parameters ...\n");

  int num_fields = LibytProcessControl::Get().param_yt_.num_fields;

  // Allocate oct data structure storage (also validates param_oct if check_data is set)
  DataStructureOutput status =
      LibytProcessControl::Get().data_structure_oct_.AllocateStorage(
          *param_oct, num_fields,
          LibytProcessControl::Get().param_libyt_.check_data);

  if (status.status != DataStructureStatus::kDataStructureSuccess) {
    logging::LogError(status.error.c_str());
    return YT_FAIL;
  }

  // Share the field list from the AMR data structure (same list, not owned)
  LibytProcessControl::Get().data_structure_oct_.SetFieldList(
      LibytProcessControl::Get().data_structure_amr_.GetFieldList(), num_fields);

  LibytProcessControl::Get().oct_parameters_set_ = true;

  logging::LogInfo("Setting oct parameters ... done.\n");
  logging::LogDebug("   %-25s = %ld\n", "num_leaves_total", param_oct->num_leaves_total);
  logging::LogDebug("   %-25s = %d\n", "num_leaves_local", param_oct->num_leaves_local);
  logging::LogDebug("   %-22s[0] = %d\n", "block_dimensions",
                    param_oct->block_dimensions[0]);
  logging::LogDebug("   %-22s[1] = %d\n", "block_dimensions",
                    param_oct->block_dimensions[1]);
  logging::LogDebug("   %-22s[2] = %d\n", "block_dimensions",
                    param_oct->block_dimensions[2]);

  return YT_SUCCESS;
}
