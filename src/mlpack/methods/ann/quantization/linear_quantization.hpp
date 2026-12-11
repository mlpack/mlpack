/**
 * @file methods/ann/quantization/linear_quantization.hpp
 * @author Mark Fischinger
 * @author Omar Shrit
 *
 * Symmetric linear quantization of a matrix of weights to a signed int8_t.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_METHODS_ANN_QUANTIZATION_LINEAR_QUANTIZATION_HPP
#define MLPACK_METHODS_ANN_QUANTIZATION_LINEAR_QUANTIZATION_HPP

#include <mlpack/prereqs.hpp>

namespace mlpack {

/**
 * Symmetric linear quantization, where the range is kept symmetric (-127 to
 * +127), and the zero point is kept as zero.
 *
 * Each weight x of the input is mapped to an integer q with
 *
 *   scale = max(abs(input)) / qMax
 *   q = clamp(round(x / scale), -qMax, qMax)
 *
 * where qMax = 127.
 *
 * The original values are approximately recovered with x ~= q * scale.
 *
 * One scale is used for the whole input matrix, so it is meant to be applied
 * to one layer at a time.
 *
 * @param MatType Type of the matrix to quantize (e.g. arma::mat, arma::fmat).
 */
template<typename MatType = arma::mat>
class LinearQuantization
{
 public:
  using ElemType = typename MatType::elem_type;

  /**
   * @param input Matrix to quantize.
   * @param output Quantized matrix, same size as the input.
   * @return Scale needed to dequantize the output.
   */
  ElemType Quantize(const MatType& input, arma::Mat<int8_t>& output) const
  {
    ElemType qMax = 127;
    ElemType maxAbs = input.is_empty() ? 0 : max(abs(vectorise(input)));
    ElemType scale = (maxAbs == 0) ? 1 : maxAbs / qMax;

    output = conv_to<arma::Mat<int8_t>>::from(
        clamp(round(input / scale), -qMax, qMax));
    return scale;
  }

  /**
   * @param input Quantized matrix.
   * @param output Dequantized matrix, same size as the input.
   * @param scale Scale returned by Quantize().
   */
  void Dequantize(const arma::Mat<int8_t>& input,
                  MatType& output,
                  const ElemType scale) const
  {
    output = conv_to<MatType>::from(input) * scale;
  }

  // Would be interesting to see if would be better to serialize the scale of
  // the quantization, but I do not know whether it is going to be better to
  // serialize the scale in the model itself, worth checking what other
  // frameworks are providing
};

} // namespace mlpack

#endif
