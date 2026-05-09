#include "libyt.h"
#include "libyt_process_control.h"
#include "logging.h"
#include "timer.h"

/**
 * \defgroup api_yt_get_OctDataPtr libyt API: yt_get_OctDataPtr
 * \fn int yt_get_OctDataPtr(void* data_ptr, yt_dtype dtype)
 * \brief Provide a pointer to the DataArrayBlock used for the oct-based AMR path.
 * \details
 * 1. Must be called after \ref yt_set_OctParameters.
 * 2. The DataArrayBlock must remain valid until \ref yt_free is called. libyt does NOT
 *    take ownership of the buffer.
 * 3. dtype must not be YT_DTYPE_UNKNOWN.
 *
 * @param data_ptr[in] Pointer to the DataArrayBlock (simulation-owned buffer)
 * @param dtype[in]    Data type of the elements in data_ptr
 * @return \ref YT_SUCCESS or \ref YT_FAIL
 */
int yt_get_OctDataPtr(void* data_ptr, yt_dtype dtype) {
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

  if (data_ptr == nullptr) {
    YT_ABORT("data_ptr must not be NULL!\n");
  }

  if (dtype == YT_DTYPE_UNKNOWN) {
    YT_ABORT("dtype must not be YT_DTYPE_UNKNOWN!\n");
  }

  logging::LogInfo("Setting oct DataArrayBlock pointer ...\n");

  LibytProcessControl::Get().data_structure_oct_.SetDataPtr(data_ptr, dtype);

  LibytProcessControl::Get().get_oct_data_ptr_ = true;
  logging::LogInfo("Setting oct DataArrayBlock pointer ... done.\n");

  return YT_SUCCESS;
}
