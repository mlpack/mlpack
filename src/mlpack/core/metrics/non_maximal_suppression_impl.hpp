/**
 * @file core/metrics/nms_metric_impl.hpp
 * @author Kartik Dutt
 *
 * Implementation of Non Maximal Suppression metric.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_CORE_METRICS_NMS_IMPL_HPP
#define MLPACK_CORE_METRICS_NMS_IMPL_HPP

// In case it hasn't been included.
#include "non_maximal_suppression.hpp"

#include <mlpack/core/util/log.hpp>

namespace mlpack {

template<bool UseCoordinates>
template<
    typename BoundingBoxesType,
    typename ConfidenceScoreType,
    typename OutputType
>
void NMS<UseCoordinates>::Evaluate(
    const BoundingBoxesType& boundingBoxes,
    const ConfidenceScoreType& confidenceScores,
    OutputType& selectedIndices,
    const double threshold)
{
  Log::Assert(boundingBoxes.n_rows >= 4, "Bounding boxes must "
      "contain at least 4 rows determining coordinates of bounding "
      "box either in {x1, y1, x2, y2} or {x, y, w, h} format.");

  Log::Assert(confidenceScores.n_rows == boundingBoxes.n_cols, "Each "
    "confidence score must correspond to 1 bounding box. Found" +
    std::to_string(confidenceScores.n_rows) + " confidence "
    "scores for " + std::to_string(boundingBoxes.n_cols) +
    " bounding boxes.");

  // Clear selected bounding boxes.
  selectedIndices.clear();

  // Obtain Sorted indices for bounding boxes according to
  // their confidence scores.
  typename GetUColType<ConfidenceScoreType>::type sortedIndices =
      sort_index(confidenceScores);

  // Pre-Compute area of each bounding box.
  BoundingBoxesType area;
  if (UseCoordinates)
  {
    area = (boundingBoxes.row(2) - boundingBoxes.row(0)) %
        (boundingBoxes.row(3) - boundingBoxes.row(1));
  }
  else
  {
    area = boundingBoxes.row(2) % boundingBoxes.row(3);
  }

  while (sortedIndices.n_elem > 0)
  {
    size_t selectedIndex = sortedIndices(sortedIndices.n_elem - 1);

    // Choose the box with the largest probability.
    selectedIndices.insert_rows(0, 1);
    selectedIndices[0] = selectedIndex;

    // Check if there are other bounding boxes to compare with.
    if (sortedIndices.n_elem == 1)
    {
      break;
    }

    // Remove the last index.
    sortedIndices = sortedIndices(arma::span(0, sortedIndices.n_rows - 2),
        arma::span());

    // Get x and y coordinates for remaining bounding boxes.
    BoundingBoxesType x2 = boundingBoxes.submat(arma::uvec(1).fill(2),
        sortedIndices);

    BoundingBoxesType x1 = boundingBoxes.submat(arma::uvec(1).fill(0),
        sortedIndices);

    BoundingBoxesType y2 = boundingBoxes.submat(arma::uvec(1).fill(3),
        sortedIndices);

    BoundingBoxesType y1 = boundingBoxes.submat(arma::uvec(1).fill(1),
        sortedIndices);

    typedef typename BoundingBoxesType::elem_type BoxElemType;
    BoxElemType selectedX2 = boundingBoxes(2, selectedIndex);
    BoxElemType selectedY2 = boundingBoxes(3, selectedIndex);
    BoxElemType selectedX1 = boundingBoxes(0, selectedIndex);
    BoxElemType selectedY1 = boundingBoxes(1, selectedIndex);

    if (!UseCoordinates)
    {
      // Change height - width representation to coordinate represention.
      x2 = x2 + x1;
      y2 = y2 + y1;
      selectedX2 = selectedX2 + selectedX1;
      selectedY2 = selectedY2 + selectedY1;
    }

    // Calculate points of intersection between the bounding box with
    // highest confidence score and remaining bounding boxes.
    x2 = clamp(x2, std::numeric_limits<BoxElemType>::lowest(), selectedX2);
    y2 = clamp(y2, std::numeric_limits<BoxElemType>::lowest(), selectedY2);
    x1 = clamp(x1, selectedX1, std::numeric_limits<BoxElemType>::max());
    y1 = clamp(y1, selectedY1, std::numeric_limits<BoxElemType>::max());

    BoundingBoxesType intersectionArea = clamp(x2 - x1, 0,
        std::numeric_limits<BoxElemType>::max()) %
        clamp(y2 - y1, 0.0, std::numeric_limits<BoxElemType>::max());

    // Calculate IoU of remaining boxes with the last bounding box with
    // the highest confidence score.
    BoundingBoxesType calculateIoU = intersectionArea /
        (area(sortedIndices).t() - intersectionArea + area(selectedIndex));

    sortedIndices = sortedIndices(find(calculateIoU <= threshold));
  }

  selectedIndices = flipud(selectedIndices);
}

template<bool UseCoordinates>
template<typename Archive>
void NMS<UseCoordinates>::serialize(
    Archive& /* ar */,
    const uint32_t /* version */)
{
  // Nothing to do here.
}

} // namespace mlpack

#endif
