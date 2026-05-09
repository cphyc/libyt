#include "libyt.h"
#include "libyt_process_control.h"
#include "logging.h"
#include "timer.h"

/**
 * \defgroup api_yt_get_OctsPtr libyt API: yt_get_OctsPtr
 * \fn int yt_get_OctsPtr(yt_oct** octs_local)
 * \brief Get pointer to the local leaf metadata array for the oct-based AMR path.
 * \details
 * 1. Must be called after \ref yt_set_OctParameters.
 * 2. The caller fills in the returned array (one \ref yt_oct per local leaf) before
 *    calling \ref yt_commit.
 * 3. Only call this when num_leaves_local > 0; if it is 0 there is nothing to fill in.
 *
 * @param octs_local[out] Pointer to the internal \ref yt_oct array is stored here
 * @return \ref YT_SUCCESS or \ref YT_FAIL
 */
int yt_get_OctsPtr(yt_oct** octs_local) {
  SET_TIMER(__PRETTY_FUNCTION__);

  // check if libyt has been initialized
  if (!LibytProcessControl::Get().libyt_initialized_) {
    YT_ABORT("Please invoke yt_initialize() before calling %s()!\n", __FUNCTION__);
  }

  // yt_set_OctParameters must be called first
  if (!LibytProcessControl::Get().oct_parameters_set_) {
    YT_ABORT("Please invoke yt_set_OctParameters() before calling %s()!\n",
             __FUNCTION__);
  }

  // No local leaves — nothing to fill in
  if (LibytProcessControl::Get().data_structure_oct_.GetParamOct().num_leaves_local <=
      0) {
    YT_ABORT("num_leaves_local == %d <= 0, you don't need to call %s()!\n",
             LibytProcessControl::Get().data_structure_oct_.GetParamOct().num_leaves_local,
             __FUNCTION__);
  }

  logging::LogInfo("Getting pointer to local oct leaf array ...\n");

  *octs_local = LibytProcessControl::Get().data_structure_oct_.GetOctsLocal();

  LibytProcessControl::Get().get_octs_ptr_ = true;
  logging::LogInfo("Getting pointer to local oct leaf array  ... done.\n");

  return YT_SUCCESS;
}
