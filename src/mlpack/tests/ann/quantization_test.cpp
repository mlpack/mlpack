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
 * Check that the quantized matrix has the right size and range, and that the
 * largest absolute value is mapped to 127.
 */
TEST_CASE("LinearQuantizationRangeTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(10, 20, arma::fill::randn);
  weights(3, 4) = 5.0; // Largest absolute value.

  LinearQuantization<> q;
  arma::Mat<int8_t> quantized;
  const double scale = q.Quantize(weights, quantized);

  REQUIRE(quantized.n_rows == weights.n_rows);
  REQUIRE(quantized.n_cols == weights.n_cols);
  REQUIRE(scale == Approx(5.0 / 127.0));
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
  const double scale = q.Quantize(weights, quantized);

  arma::mat dequantized;
  q.Dequantize(quantized, scale, dequantized);

  REQUIRE(dequantized.n_rows == weights.n_rows);
  REQUIRE(dequantized.n_cols == weights.n_cols);
  REQUIRE(abs(dequantized - weights).max() <= scale / 2 + 1e-12);
}

/**
 * Check that fewer bits give a smaller range and a larger error.
 */
TEST_CASE("LinearQuantizationNumBitsTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(50, 30, arma::fill::randn);

  LinearQuantization<> q8(8), q4(4);
  arma::Mat<int8_t> quantized8, quantized4;
  const double scale8 = q8.Quantize(weights, quantized8);
  const double scale4 = q4.Quantize(weights, quantized4);

  REQUIRE(quantized4.min() >= -7);
  REQUIRE(quantized4.max() <= 7);

  arma::mat dequantized8, dequantized4;
  q8.Dequantize(quantized8, scale8, dequantized8);
  q4.Dequantize(quantized4, scale4, dequantized4);
  REQUIRE(abs(dequantized4 - weights).max() >
      abs(dequantized8 - weights).max());
}

/**
 * Check that an all-zero matrix stays zero.
 */
TEST_CASE("LinearQuantizationZeroTest", "[QuantizationTest][tiny]")
{
  arma::mat weights(5, 5, arma::fill::zeros);

  LinearQuantization<> q;
  arma::Mat<int8_t> quantized;
  const double scale = q.Quantize(weights, quantized);

  arma::mat dequantized;
  q.Dequantize(quantized, scale, dequantized);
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
  const float scale = q.Quantize(weights, quantized);

  arma::fmat dequantized;
  q.Dequantize(quantized, scale, dequantized);
  REQUIRE(abs(dequantized - weights).max() <= scale / 2 + 1e-6);
}

/**
 * Check that an invalid number of bits throws.
 */
TEST_CASE("LinearQuantizationInvalidNumBitsTest", "[QuantizationTest][tiny]")
{
  REQUIRE_THROWS_AS(LinearQuantization<>(1), std::invalid_argument);
  REQUIRE_THROWS_AS(LinearQuantization<>(9), std::invalid_argument);
}
