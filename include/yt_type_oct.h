#ifndef LIBYT_PROJECT_INCLUDE_YT_TYPE_OCT_H_
#define LIBYT_PROJECT_INCLUDE_YT_TYPE_OCT_H_

/**
 * \file yt_type_oct.h
 */

#include "yt_macro.h"

/**
 * \struct yt_param_oct
 * \brief Parameters describing the oct/block-structured AMR topology for this timestep.
 *
 * \rst
 * .. note::
 *
 *    ``block_dimensions`` must be the same for every leaf and must remain constant
 *    for the lifetime of a single in situ session.
 * \endrst
 */
typedef struct yt_param_oct {
  long num_leaves_total;    /*!< Total number of leaves across all MPI ranks */
  int  num_leaves_local;    /*!< Number of leaves owned by this MPI rank */
  int  block_dimensions[3]; /*!< Number of cells per leaf along each x,y,z direction */

#ifdef __cplusplus
  yt_param_oct() {
    num_leaves_total = LNG_UNDEFINED;
    num_leaves_local = 0;
    for (int d = 0; d < 3; d++) {
      block_dimensions[d] = INT_UNDEFINED;
    }
  }
#endif  // #ifdef __cplusplus

} yt_param_oct;

/**
 * \struct yt_oct
 * \brief Per-leaf metadata for the oct-based AMR path.
 *
 * \rst
 * .. note::
 *
 *    The order in which local leaves are listed in the ``yt_oct`` array must match
 *    the order of the corresponding slices in the ``DataArrayBlock`` passed to
 *    \ref yt_get_OctDataPtr.  That is, leaf at index ``i`` in the metadata array
 *    corresponds to column ``i`` (third axis) of the DataArrayBlock.
 * \endrst
 */
typedef struct yt_oct {
  int    level;   /*!< AMR level (0 = coarsest / root level) */
  double pos[3];  /*!< Leaf centre position in code units (x, y, z) */

#ifdef __cplusplus
  yt_oct() {
    level = INT_UNDEFINED;
    for (int d = 0; d < 3; d++) {
      pos[d] = DBL_UNDEFINED;
    }
  }
#endif  // #ifdef __cplusplus

} yt_oct;

#endif  // LIBYT_PROJECT_INCLUDE_YT_TYPE_OCT_H_
