/**
 * @file tests/ann/quantization_test.cpp
 * @author Mark Fischinger
 * @author Omar Shrit
 *
 * Tests for the quantization strategies of neural network weights.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#include <mlpack/core.hpp>
#include <mlpack/methods/ann/ann.hpp>

#include "../catch.hpp"

using namespace mlpack;

/**
 * Check that the quantized matrix has the right size and range.
 */
TEST_CASE("LinearQuantizationRangeTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(10, 20, arma::fill::randn);
  weights(3, 4) = 20.0;

  LinearQuantization<> q;
  arma::Mat<int8_t> quantized;
  double scale = q.Quantize(weights, quantized);

  REQUIRE(quantized.n_rows == weights.n_rows);
  REQUIRE(quantized.n_cols == weights.n_cols);
  REQUIRE(scale == Approx(20.0 / 127.0));
  REQUIRE(quantized(3, 4) == 127);
  REQUIRE(quantized.min() >= -127);
  REQUIRE(quantized.max() <= 127);
}

/**
 * Check that the dequantized matrix is within half a scale step of the
 * original matrix.
 */
TEST_CASE("LinearQuantizationRoundTripTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(50, 30, arma::fill::randn);

  LinearQuantization<> q;
  arma::Mat<int8_t> quantized;
  double scale = q.Quantize(weights, quantized);

  arma::mat dequantized;
  q.Dequantize(quantized, dequantized, scale);

  REQUIRE(dequantized.n_rows == weights.n_rows);
  REQUIRE(dequantized.n_cols == weights.n_cols);
  REQUIRE(abs(dequantized - weights).max() <= scale / 2 + 1e-12);
}

/**
 * Check that an all-zero matrix stays zero.
 */
TEST_CASE("LinearQuantizationZeroTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(5, 5, arma::fill::zeros);

  LinearQuantization<> q;
  arma::Mat<int8_t> quantized;
  double scale = q.Quantize(weights, quantized);

  arma::mat dequantized;
  q.Dequantize(quantized, dequantized, scale);
  REQUIRE(arma::all(arma::vectorise(quantized) == 0));
  REQUIRE(arma::all(arma::vectorise(dequantized) == 0));
}

/**
 * Check that float matrices can be quantized too.
 */
TEST_CASE("LinearQuantizationFloatTest", "[QuantizationTest][tiny]")
{
  arma::fmat weights(10, 10, arma::fill::randn);

  LinearQuantization<arma::fmat> q;
  arma::Mat<int8_t> quantized;
  float scale = q.Quantize(weights, quantized);

  arma::fmat dequantized;
  q.Dequantize(quantized, dequantized, scale);
  REQUIRE(abs(dequantized - weights).max() <= scale / 2 + 1e-6);
}
