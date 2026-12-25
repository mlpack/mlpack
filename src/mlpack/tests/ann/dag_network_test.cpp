/**
 * @file tests/dag_network_test.cpp
 * @author Andrew Furey
 *
 * Tests the DAGNetwork.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_ENABLE_ANN_SERIALIZATION
  #define MLPACK_ENABLE_ANN_SERIALIZATION
#endif
#include <mlpack/core.hpp>
#include <mlpack/methods/ann/ann.hpp>

#include "../catch.hpp"
#include "../serialization.hpp"

using namespace mlpack;

template<typename MatType = arma::mat, typename ModelType>
void TestNetwork(ModelType& model,
                 MatType& trainData,
                 MatType& trainLabels,
                 MatType& testData,
                 MatType& testLabels,
                 const size_t maxEpochs,
                 const double classificationErrorThreshold)
{
  ens::RMSProp opt(0.01, 32, 0.88, 1e-8, trainData.n_cols * maxEpochs, -100);
  model.Train(trainData, trainLabels, opt);

  MatType predictionTemp;
  model.Predict(testData, predictionTemp);
  MatType prediction = arma::zeros<MatType>(1, predictionTemp.n_cols);

  for (size_t i = 0; i < predictionTemp.n_cols; ++i)
  {
    prediction(i) = arma::as_scalar(arma::find(
        arma::max(predictionTemp.col(i)) == predictionTemp.col(i), 1));
  }

  size_t correct = accu(prediction == testLabels);

  double classificationError = 1 - double(correct) / testData.n_cols;
  REQUIRE(classificationError <= classificationErrorThreshold);
}

template<typename MatType = arma::mat, typename ModelType>
void CheckCopy(ModelType* network1,
               MatType& trainData,
               MatType& trainLabels)
{
  ens::RMSProp opt(0.01, 32, 0.88, 1e-8, trainData.n_cols, -1);
  network1->Train(trainData, trainLabels, opt);

  arma::mat predictions1;
  network1->Predict(trainData, predictions1);

  ModelType network2;
  network2 = *network1;
  delete network1;

  // Deallocating all of network1's memory, so that network2 does not use any
  // of that memory.
  arma::mat predictions2;
  network2.Predict(trainData, predictions2);
  CheckMatrices(predictions1, predictions2);
}

// network1 should be allocated with `new`, and trained on some data.
template<typename MatType = arma::mat, typename ModelType>
void CheckMove(ModelType* network1,
               MatType& trainData,
               MatType& trainLabels)
{
  ens::RMSProp opt(0.01, 32, 0.88, 1e-8, trainData.n_cols, -1);
  network1->Train(trainData, trainLabels, opt);

  arma::mat predictions1;
  network1->Predict(trainData, predictions1);
  ModelType network2(std::move(*network1));
  delete network1;

  // Deallocating all of network1's memory, so that network2 does not use any
  // of that memory.
  arma::mat predictions2;
  network2.Predict(trainData, predictions2);
  CheckMatrices(predictions1, predictions2);
}

/**
 * Check whether copying and moving Vanila network is working or not.
 */
TEST_CASE("CheckCopyVanillaDAGNetworkTest", "[DAGNetworkTest]")
{
  arma::mat trainData;
  if (!Load("thyroid_train.csv", trainData))
    FAIL("Cannot open thyroid_train.csv");

  arma::mat trainLabels = trainData.row(trainData.n_rows - 1) - 1;
  trainData.shed_row(trainData.n_rows - 1);

  DAGNetwork<> *model = new DAGNetwork<>();
  size_t layer1 = model->Add<Linear>(8);
  size_t layer2 = model->Add<Sigmoid>();
  size_t layer3 = model->Add<Linear>(3);
  size_t layer4 = model->Add<LogSoftMax>();
  model->Connect(layer1, layer2);
  model->Connect(layer2, layer3);
  model->Connect(layer3, layer4);

  CheckCopy(model, trainData, trainLabels);
}

TEST_CASE("CheckMoveVanillaDAGNetworkTest", "[DAGNetworkTest]")
{
  arma::mat trainData;
  if (!Load("thyroid_train.csv", trainData))
    FAIL("Cannot open thyroid_train.csv");

  arma::mat trainLabels = trainData.row(trainData.n_rows - 1) - 1;
  trainData.shed_row(trainData.n_rows - 1);

  DAGNetwork<> *model = new DAGNetwork();
  size_t layer1 = model->Add<Linear>(8);
  size_t layer2 = model->Add<Sigmoid>();
  size_t layer3 = model->Add<Linear>(3);
  size_t layer4 = model->Add<LogSoftMax>();
  model->Connect(layer1, layer2);
  model->Connect(layer2, layer3);
  model->Connect(layer3, layer4);

  CheckMove(model, trainData, trainLabels);
}

/**
 * Check whether copying on DAG network is working or not.
 * Uses element-wise addition and concatenation skip connection layers.
 */
TEST_CASE("CheckCopyDAGNetworkTest", "[DAGNetworkTest]")
{
  arma::mat trainData;
  if (!Load("thyroid_train.csv", trainData))
    FAIL("Cannot open thyroid_train.csv");

  arma::mat trainLabels = trainData.row(trainData.n_rows - 1) - 1;
  trainData.shed_row(trainData.n_rows - 1);

  DAGNetwork<> *model = new DAGNetwork<>();
  size_t layer0 = model->Add<Linear>(10);
  size_t layer1 = model->Add<Sigmoid>();
  size_t layer2 = model->Add<Sigmoid>();
  size_t layer3 = model->Add<Linear>(20);
  size_t layer4 = model->Add<Identity>();

  size_t layer5 = model->Add<Linear>(3);
  size_t layer6 = model->Add<LogSoftMax>();

  model->Connect(layer0, layer1);
  model->Connect(layer0, layer2);
  model->Connect(layer0, layer3);

  model->Connect(layer1, layer4);
  model->Connect(layer2, layer4);
  model->SetConnection(layer4, CONCATENATE);
  model->SetAxis(layer4, 0);

  model->Connect(layer3, layer5);
  model->Connect(layer4, layer5);
  model->SetConnection(layer5, ADDITION);

  model->Connect(layer5, layer6);

  CheckCopy(model, trainData, trainLabels);
}

/**
 * Check whether moving on DAG network is working or not.
 * Uses element-wise addition and concatenation skip connection layers.
 */
TEST_CASE("CheckMoveDAGNetworkTest", "[DAGNetworkTest]")
{
  arma::mat trainData;
  if (!Load("thyroid_train.csv", trainData))
    FAIL("Cannot open thyroid_train.csv");

  arma::mat trainLabels = trainData.row(trainData.n_rows - 1) - 1;
  trainData.shed_row(trainData.n_rows - 1);

  DAGNetwork<> *model = new DAGNetwork<>();
  size_t layer0 = model->Add<Linear>(10);
  size_t layer1 = model->Add<Sigmoid>();
  size_t layer2 = model->Add<Sigmoid>();
  size_t layer3 = model->Add<Linear>(20);
  size_t layer4 = model->Add<Identity>();

  size_t layer5 = model->Add<Linear>(3);
  size_t layer6 = model->Add<LogSoftMax>();

  model->Connect(layer0, layer1);
  model->Connect(layer0, layer2);
  model->Connect(layer0, layer3);

  model->Connect(layer1, layer4);
  model->Connect(layer2, layer4);
  model->SetConnection(layer4, CONCATENATE);
  model->SetAxis(layer4, 0);

  model->Connect(layer3, layer5);
  model->Connect(layer4, layer5);
  model->SetConnection(layer5, ADDITION);

  model->Connect(layer5, layer6);

  CheckMove(model, trainData, trainLabels);
}

TEST_CASE("DAGNetworkSetAxisOnNonExistentLayer", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  model.Add<Linear>(2); // id == 0

  REQUIRE_THROWS_AS(model.SetAxis(1, 0), std::logic_error); // id == 1
}

TEST_CASE("DAGNetworkConnectNonExistentChild", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  size_t a = model.Add<Linear>(2);
  size_t b = model.Add<Linear>(2);

  model.Connect(a, b);
  REQUIRE_THROWS_AS(model.Connect(b, 2), std::logic_error);
}

template <typename MatType>
using LinearMatType = Linear<MatType>;

template<typename MatType>
using ExampleModel =
  DAGNetwork<MeanSquaredError, RandomInitialization, MatType>;

TEST_CASE("DAGNetworkUseNetworkMatType", "[DAGNetworkTest]")
{
  ExampleModel<arma::mat> model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  size_t a = model.Add<LinearMatType>(2);
  size_t b = model.Add<LinearMatType>(2);
  model.Connect(a, b);

  REQUIRE_NOTHROW(model.Predict(testInput, testOutput));
}

void CheckConcatenation(arma::mat& input,
                        arma::mat& expectedOutput,
                        std::vector<size_t>& inputDimensions,
                        size_t axis,
                        bool useAxis = true)
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model =
    DAGNetwork(MeanSquaredError(), ConstInitialization(1.0f));

  model.InputDimensions() = inputDimensions;

  arma::mat testOutput;

  size_t a = model.Add<Identity>();
  size_t b = model.Add<Identity>();
  size_t c = model.Add<Identity>();
  model.Connect(a, b);
  model.Connect(b, c);
  model.Connect(a, c);

  if (useAxis)
    model.SetAxis(c, axis);

  model.Predict(input, testOutput);
  CheckMatrices(testOutput, expectedOutput);
}

TEST_CASE("DAGNetworkTestElementWiseAddition", "[DAGNetworkTest]")
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model =
    DAGNetwork(MeanSquaredError(), ConstInitialization(1.0f));

  size_t a = model.Add<Identity>();
  size_t b = model.Add<Identity>();
  size_t c = model.Add<Identity>();
  size_t d = model.Add<Identity>();

  model.Connect(a, b);
  model.Connect(a, c);
  model.Connect(b, d);
  model.Connect(c, d);
  model.SetConnection(d, ADDITION);

  arma::mat input = arma::ones(10);
  arma::mat expectedOutput = input * 2;
  arma::mat output;

  std::vector<size_t> inputDimensions = { 10 };

  model.Forward(input, output);
  CheckMatrices(output, expectedOutput);
}

TEST_CASE("DAGNetworkTestElementWiseAdditionThreeParents", "[DAGNetworkTest]")
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model =
    DAGNetwork(MeanSquaredError(), ConstInitialization(1.0f));

  size_t a = model.Add<Identity>();
  size_t b = model.Add<Identity>();
  size_t c = model.Add<Identity>();
  size_t d = model.Add<Identity>();
  size_t e = model.Add<Identity>();

  model.Connect(a, b);
  model.Connect(a, c);
  model.Connect(a, d);
  model.Connect(b, e);
  model.Connect(c, e);
  model.Connect(d, e);
  model.SetConnection(e, ADDITION);

  arma::mat input(10, 3, arma::fill::randn);
  arma::mat expectedOutput = input * 3;
  arma::mat output;

  model.Forward(input, output);
  CheckMatrices(output, expectedOutput);
}

TEST_CASE("DAGNetworkTestConcatAxis0", "[DAGNetworkTest]")
{
  size_t axis = 0;
  arma::mat input = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  arma::mat expectedOutput = arma::mat({
    0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7,
    8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15
  }).t();

  std::vector<size_t> inputDimensions = { 2, 2, 2, 2 };
  CheckConcatenation(input, expectedOutput, inputDimensions, axis);
}

TEST_CASE("DAGNetworkTestConcatAxis1", "[DAGNetworkTest]")
{
  size_t axis = 1;
  arma::mat input = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  arma::mat expectedOutput = arma::mat({
    0, 1, 2, 3, 0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7,
    8, 9, 10, 11, 8, 9, 10, 11,
    12, 13, 14, 15, 12, 13, 14, 15
  }).t();

  std::vector<size_t> inputDimensions = { 2, 2, 2, 2 };
  CheckConcatenation(input, expectedOutput, inputDimensions, axis);
}

TEST_CASE("DAGNetworkTestConcatAxis2", "[DAGNetworkTest]")
{
  size_t axis = 2;
  arma::mat input = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  arma::mat expectedOutput = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7,
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 9, 10, 11, 12, 13, 14, 15,
    8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  std::vector<size_t> inputDimensions = { 2, 2, 2, 2 };
  CheckConcatenation(input, expectedOutput, inputDimensions, axis);
}

TEST_CASE("DAGNetworkTestConcatAxis3", "[DAGNetworkTest]")
{
  size_t axis = 3;
  arma::mat input = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  arma::mat expectedOutput = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  std::vector<size_t> inputDimensions = { 2, 2, 2, 2 };
  CheckConcatenation(input, expectedOutput, inputDimensions, axis);
}

TEST_CASE("DAGNetworkConnectNonExistentParent", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  size_t a = model.Add<Linear>(2);
  size_t b = model.Add<Linear>(2);

  model.Connect(a, b);
  REQUIRE_THROWS_AS(model.Connect(a, 2), std::logic_error);
}

TEST_CASE("DAGNetworkParentIsChild", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  size_t parent = model.Add<Linear>(2);

  REQUIRE_THROWS_AS(model.Connect(parent, parent), std::logic_error);
}

TEST_CASE("DAGNetworkCheckEmptyGraphTest", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput),
                    std::invalid_argument);
}

TEST_CASE("DAGNetworkCheckNoOutputLayers", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);
  size_t layer3 = model.Add<Linear>(10);

  model.Connect(layer0, layer1);
  model.Connect(layer1, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer3, layer0);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkCheckNoInputLayers", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);
  size_t layer3 = model.Add<Linear>(10);

  model.Connect(layer0, layer1);
  model.Connect(layer1, layer2);
  model.Connect(layer2, layer0);
  model.Connect(layer2, layer3);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkCheckCycle", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);
  size_t layer3 = model.Add<Linear>(10);
  size_t layer4 = model.Add<Linear>(10);
  size_t layer5 = model.Add<Linear>(10);

  model.Connect(layer0, layer1);
  model.Connect(layer1, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer3, layer4);
  model.Connect(layer4, layer2);
  model.Connect(layer3, layer5);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkNoAxisForConcatenation", "[DAGNetworkTest]")
{
  arma::mat input = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  }).t();

  arma::mat expectedOutput = arma::mat({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  }).t();

  std::vector<size_t> inputDimensions = { 2, 2, 2, 2 };
  CheckConcatenation(input, expectedOutput, inputDimensions, 0, false);
}

TEST_CASE("DAGNetworkConcatenationAxisOutOfBounds", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(2);
  size_t layer1 = model.Add<Linear>(2);
  size_t layer2 = model.Add<Linear>(5);
  size_t layer3 = model.Add<Linear>(5);

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);
  model.SetAxis(layer3, 1);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkComputeConcatDimensions", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 7, 7, 3 };

  size_t layer0 = model.Add<Convolution>(1, 3, 3);
  size_t layer1 = model.Add<Convolution>(3, 3, 3, 1, 1, 1, 1);
  size_t layer2 = model.Add<Convolution>(1, 3, 3, 1, 1, 1, 1);
  size_t layer3 = model.Add<Convolution>(1, 5, 5);

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);

  model.SetConnection(layer3, CONCATENATE);
  model.SetAxis(layer3, 2);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  std::vector<size_t> expectedOutputDimensions = { 1, 1, 1 };
  REQUIRE(model.OutputDimensions() == expectedOutputDimensions);
}

/*
 * Test default skip connection is concatenation along last axis.
 */
TEST_CASE("DAGNetworkComputeOutputDimensionsImplicit", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 7, 7, 3 };

  size_t layer0 = model.Add<Convolution>(1, 3, 3);
  size_t layer1 = model.Add<Convolution>(3, 3, 3, 1, 1, 1, 1);
  size_t layer2 = model.Add<Convolution>(1, 3, 3, 1, 1, 1, 1);
  size_t layer3 = model.Add<Convolution>(1, 5, 5);

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  std::vector<size_t> expectedOutputDimensions = { 1, 1, 1 };
  REQUIRE(model.OutputDimensions() == expectedOutputDimensions);
}

TEST_CASE("DAGNetworkComputeAdditionDimensions", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 7, 7, 3 };

  size_t layer0 = model.Add<Convolution>(1, 3, 3);
  size_t layer1 = model.Add<Convolution>(3, 3, 3, 1, 1, 1, 1);
  size_t layer2 = model.Add<Convolution>(3, 3, 3, 1, 1, 1, 1);
  size_t layer3 = model.Add<Identity>();

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);

  model.SetConnection(layer3, ADDITION);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  std::vector<size_t> expectedOutputDimensions = { 5, 5, 3 };
  REQUIRE(model.OutputDimensions() == expectedOutputDimensions);
}

TEST_CASE("DAGNetworkIncorrectInputDimensions", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 5 };

  model.Add<Linear>(4);

  arma::mat testInput = arma::ones(6); // 5 != 6
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkWrongDimensionsForConcat", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 13, 13, 3 };

  size_t layer0 = model.Add<Identity>();
  size_t layer1 = model.Add<Convolution>(1, 3, 3);
  size_t layer2 = model.Add<Convolution>(3, 3, 3);
  size_t layer3 = model.Add<Identity>();

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);

  model.SetConnection(layer3, CONCATENATE);
  model.SetAxis(layer3, 1);

  arma::mat testInput = arma::ones(13 * 13 * 3);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkWrongDimensionsForAddition", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 20 };

  size_t layer0 = model.Add<Identity>();
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(15);
  size_t layer3 = model.Add<Identity>();

  model.Connect(layer0, layer1);
  model.Connect(layer0, layer2);
  model.Connect(layer2, layer3);
  model.Connect(layer1, layer3);

  model.SetConnection(layer3, ADDITION);

  arma::mat testInput = arma::ones(20);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkMultipleOutputsTest", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);
  size_t layer3 = model.Add<Linear>(10);

  model.Connect(layer1, layer3);
  model.Connect(layer0, layer1);
  model.Connect(layer1, layer2);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkMultipleInputsTest", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);
  size_t layer3 = model.Add<Linear>(10);

  model.Connect(layer0, layer2);
  model.Connect(layer1, layer2);
  model.Connect(layer2, layer3);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

TEST_CASE("DAGNetworkForestTest", "[DAGNetworkTest]")
{
  DAGNetwork model;
  model.InputDimensions() = { 6 };

  size_t layer0 = model.Add<Linear>(10);
  size_t layer1 = model.Add<Linear>(10);
  size_t layer2 = model.Add<Linear>(10);

  size_t layer3 = model.Add<Linear>(10);
  size_t layer4 = model.Add<Linear>(10);
  size_t layer5 = model.Add<Linear>(10);

  model.Connect(layer0, layer1);
  model.Connect(layer1, layer2);

  model.Connect(layer3, layer4);
  model.Connect(layer4, layer5);

  arma::mat testInput = arma::ones(6);
  arma::mat testOutput;

  REQUIRE_THROWS_AS(model.Predict(testInput, testOutput), std::logic_error);
}

/*
 * Test case that uses the output of a layer multiple times.
 */
TEST_CASE("DAGNetworkDiamondTest", "[DAGNetworkTest][tiny]")
{
   /*
    *
    *    Example that an FFN could not do.
    *
    *         -- B ----
    *        /     \   \
    *      A ------ C -- D
    * 
    */

  DAGNetwork dagnet;

  dagnet.InputDimensions() = { 6 };

  size_t layerA = dagnet.Add<Linear>(4);
  size_t layerB = dagnet.Add<Linear>(4);
  size_t layerC = dagnet.Add<Linear>(4);
  size_t layerD = dagnet.Add<Linear>(4);

  dagnet.Connect(layerA, layerC);
  dagnet.Connect(layerA, layerB);
  dagnet.Connect(layerB, layerC);
  dagnet.SetConnection(layerC, CONCATENATE);
  dagnet.SetAxis(layerC, 0);

  dagnet.Connect(layerB, layerD);
  dagnet.Connect(layerC, layerD);
  dagnet.SetConnection(layerD, CONCATENATE);
  dagnet.SetAxis(layerD, 0);


  arma::mat testInput = arma::ones(6);
  arma::mat dagnetOutput;

  REQUIRE_NOTHROW(dagnet.Predict(testInput, dagnetOutput));
  std::vector<size_t> expectedOutputDims = { 4 };
  REQUIRE(dagnet.OutputDimensions() == expectedOutputDims);
}

template <typename MatType>
using Model = DAGNetwork<MeanSquaredError, RandomInitialization, MatType>;

template<template<typename> typename ModelType = Model,
        typename MatType = arma::mat>
size_t AddLinearRelu(ModelType<MatType>& model) {
  MultiLayer<MatType> hiddenLayer;
  hiddenLayer.template Add<Linear>(2);
  hiddenLayer.template Add<LeakyReLU>(0.1f);

  return model.Add(hiddenLayer);
}

TEST_CASE("DAGNetworkAddMultiLayer", "[DAGNetworkTest]")
{
  Model<arma::mat> model;

  size_t a = AddLinearRelu<Model, arma::mat>(model);
  size_t b = AddLinearRelu<Model, arma::mat>(model);
  size_t c = AddLinearRelu<Model, arma::mat>(model);

  model.Connect(a, b);
  model.Connect(b, c);

  arma::mat actual = arma::mat({ { 1.5f, -2.0f} }).t();
  arma::mat input  = arma::mat({ { 4.5f, -2.0f} }).t();

  REQUIRE_NOTHROW(model.Evaluate(input, actual));
}

/*
 * Accumulate gradient and reset to zero properly with concatenation
 * skip connection layer.
 */
TEST_CASE("DAGNetworkGradientAccumulatesAndResetsToZeroUsingConcatenation",
    "[DAGNetworkTest][tiny]")
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model =
    DAGNetwork(MeanSquaredError(), ConstInitialization(1.0f));

  size_t a = model.Add<Add>();
  size_t b = model.Add<Add>();
  size_t c = model.Add<Add>();

  model.Connect(a, b);
  model.Connect(a, c);
  model.Connect(b, c);
  model.SetAxis(c, 0);

  arma::mat input  = arma::ones(2);
  arma::mat actual = arma::ones(4);
  arma::mat output;

  arma::mat deltaLoss = arma::ones(4);
  arma::mat gradients;
  arma::mat expectedGradients = arma::mat({2, 2, 1, 1, 1, 1, 1, 1}).t();
  MeanSquaredError lossFunction;

  model.Forward(input, output);
  model.Backward(input, output, deltaLoss, gradients);

  CheckMatrices(gradients, expectedGradients);

  // Gradients at layer a should have been set to zero.
  model.Forward(input, output);
  model.Backward(input, output, deltaLoss, gradients);
  CheckMatrices(gradients, expectedGradients);
}

/*
 * Accumulate gradient and reset to zero properly with residual
 * (element-wise addition) skip connection layer.
 */
TEST_CASE("DAGNetworkGradientAccumulatesAndResetsToZeroAddition",
          "[DAGNetworkTest]")
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model =
    DAGNetwork(MeanSquaredError(), ConstInitialization(1.0f));

  size_t a = model.Add<Add>();
  size_t b = model.Add<Add>();
  size_t c = model.Add<Add>();

  model.Connect(a, b);
  model.Connect(a, c);
  model.Connect(b, c);
  model.SetConnection(c, ADDITION);

  arma::mat input  = arma::ones(2);
  arma::mat actual = arma::ones(2);
  arma::mat output;

  arma::mat deltaLoss = arma::ones(2);
  arma::mat gradients;
  arma::mat expectedGradients = arma::mat({2, 2, 1, 1, 1, 1}).t();
  MeanSquaredError lossFunction;

  model.Forward(input, output);
  model.Backward(input, output, deltaLoss, gradients);

  CheckMatrices(gradients, expectedGradients);

  // Gradients at layer a should have been set to zero.
  model.Forward(input, output);
  model.Backward(input, output, deltaLoss, gradients);
  CheckMatrices(gradients, expectedGradients);
}

TEST_CASE("DAGNetworkSerializationTest", "[DAGNetworkTest]")
{
  arma::mat trainData;
  if (!Load("thyroid_train.csv", trainData))
    FAIL("Cannot open thyroid_train.csv");

  arma::mat trainLabels = trainData.row(trainData.n_rows - 1);
  trainData.shed_row(trainData.n_rows - 1);
  trainLabels -= 1; // The labels should be between 0 and numClasses - 1.

  arma::mat testData;
  if (!Load("thyroid_test.csv", testData))
    FAIL("Cannot load dataset thyroid_test.csv");

  arma::mat testLabels = testData.row(testData.n_rows - 1);
  testData.shed_row(testData.n_rows - 1);
  testLabels -= 1; // The labels should be between 0 and numClasses - 1.

  // Vanilla neural net with logistic activation function.
  // Because 92% of the patients are not hyperthyroid the neural
  // network must be significant better than 92%.
  DAGNetwork model;
  size_t linear_layer_1 = model.Add<Linear>(8);
  size_t sigmoid_layer_2 = model.Add<Sigmoid>();
  size_t dropout_layer_3 = model.Add<Dropout>();
  size_t linear_layer_4 = model.Add<Linear>(3);
  size_t logsoftmax_layer_5 = model.Add<LogSoftMax>();

  model.Connect(linear_layer_1, sigmoid_layer_2);
  model.Connect(sigmoid_layer_2, dropout_layer_3);
  model.Connect(dropout_layer_3, linear_layer_4);
  model.Connect(linear_layer_4, logsoftmax_layer_5);

  ens::RMSProp opt(0.01, 32, 0.88, 1e-8, trainData.n_cols /* 1 epoch */, -1);

  model.Train(trainData, trainLabels, opt);

  DAGNetwork xmlModel, jsonModel, binaryModel;
  xmlModel.Add<Linear>(10); // Layer that will get removed.

  // Serialize into other models.
  SerializeObjectAll(model, xmlModel, jsonModel, binaryModel);

  arma::mat predictions, xmlPredictions, jsonPredictions, binaryPredictions;
  model.Predict(testData, predictions);
  xmlModel.Predict(testData, xmlPredictions);
  jsonModel.Predict(testData, jsonPredictions);
  binaryModel.Predict(testData, binaryPredictions);

  CheckMatrices(predictions, xmlPredictions, jsonPredictions,
      binaryPredictions);
}

TEST_CASE("DAGNetworkLayerNamesTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  size_t a = model.Add<Linear>(4);
  size_t b = model.Add<Linear>(2);
  size_t c = model.Add<Sigmoid>();
  model.SetName(a, "fc1");
  model.SetName(b, "fc2");

  REQUIRE(model.LayerId("fc1") == a);
  REQUIRE(model.LayerId("fc2") == b);
  REQUIRE(model.LayerName(a) == "fc1");
  REQUIRE(model.LayerName(b) == "fc2");
  REQUIRE(model.LayerName(c) == "");
}

TEST_CASE("DAGNetworkLayerNameErrorsTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  size_t a = model.Add<Linear>(4);
  size_t b = model.Add<Linear>(2);
  model.SetName(a, "fc1");

  REQUIRE_THROWS_AS(model.SetName(b, "fc1"), std::logic_error);
  REQUIRE_THROWS_AS(model.SetName(5, "fc5"), std::logic_error);
  REQUIRE_THROWS_AS(model.SetName(b, ""), std::logic_error);
  REQUIRE_THROWS_AS(model.LayerId("unknown"), std::logic_error);
  REQUIRE_THROWS_AS(model.LayerName(5), std::logic_error);
  REQUIRE_THROWS_AS(model.Connect("fc1", "unknown"), std::logic_error);
  REQUIRE_THROWS_AS(model.Connect("unknown", "fc1"), std::logic_error);
  REQUIRE_THROWS_AS(model.SetAxis("unknown", 0), std::logic_error);
  REQUIRE_THROWS_AS(model.SetConnection("unknown", ADDITION),
      std::logic_error);
  REQUIRE_THROWS_AS(model.Connect("fc1", "fc1"), std::logic_error);

  REQUIRE_NOTHROW(model.SetName(a, "fc1"));
  REQUIRE(model.LayerId("fc1") == a);
}

TEST_CASE("DAGNetworkLayerRenameTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  size_t a = model.Add<Linear>(4);
  size_t b = model.Add<Linear>(2);
  model.SetName(a, "first");
  model.SetName(a, "renamed");

  REQUIRE(model.LayerId("renamed") == a);
  REQUIRE(model.LayerName(a) == "renamed");
  REQUIRE_THROWS_AS(model.LayerId("first"), std::logic_error);

  model.SetName(b, "first");
  REQUIRE(model.LayerId("first") == b);
}

TEST_CASE("DAGNetworkConnectByNameTest", "[DAGNetworkTest]")
{
  arma::mat input = arma::randu<arma::mat>(6, 10);
  arma::mat output1, output2;

  DAGNetwork<MeanSquaredError, ConstInitialization> model1(
      MeanSquaredError(), ConstInitialization(0.5));
  model1.InputDimensions() = { 6 };
  size_t a = model1.Add<Linear>(4);
  size_t b = model1.Add<Sigmoid>();
  size_t c = model1.Add<Linear>(2);
  model1.Connect(a, b);
  model1.Connect(b, c);

  DAGNetwork<MeanSquaredError, ConstInitialization> model2(
      MeanSquaredError(), ConstInitialization(0.5));
  model2.InputDimensions() = { 6 };
  model2.SetName(model2.Add<Linear>(4), "fc1");
  model2.SetName(model2.Add<Sigmoid>(), "act");
  model2.SetName(model2.Add<Linear>(2), "fc2");
  model2.Connect("fc1", "act");
  model2.Connect("act", "fc2");

  model1.Predict(input, output1);
  model2.Predict(input, output2);
  CheckMatrices(output1, output2);
}

TEST_CASE("DAGNetworkSetAxisByNameTest", "[DAGNetworkTest]")
{
  arma::mat input = arma::regspace<arma::mat>(0, 15);
  arma::mat output1, output2;

  DAGNetwork<MeanSquaredError, ConstInitialization> model1(
      MeanSquaredError(), ConstInitialization(1.0));
  model1.InputDimensions() = { 4, 4 };
  size_t a = model1.Add<Identity>();
  size_t b = model1.Add<Identity>();
  size_t c = model1.Add<Identity>();
  model1.Connect(a, b);
  model1.Connect(b, c);
  model1.Connect(a, c);
  model1.SetAxis(c, 0);

  DAGNetwork<MeanSquaredError, ConstInitialization> model2(
      MeanSquaredError(), ConstInitialization(1.0));
  model2.InputDimensions() = { 4, 4 };
  model2.SetName(model2.Add<Identity>(), "in");
  model2.SetName(model2.Add<Identity>(), "mid");
  model2.SetName(model2.Add<Identity>(), "cat");
  model2.Connect("in", "mid");
  model2.Connect("mid", "cat");
  model2.Connect("in", "cat");
  model2.SetAxis("cat", 0);

  model1.Predict(input, output1);
  model2.Predict(input, output2);
  REQUIRE(output2.n_rows == 32);
  CheckMatrices(output1, output2);
}

TEST_CASE("DAGNetworkSetConnectionByNameTest", "[DAGNetworkTest]")
{
  DAGNetwork<MeanSquaredError, ConstInitialization> model(
      MeanSquaredError(), ConstInitialization(1.0));
  model.SetName(model.Add<Identity>(), "in");
  model.SetName(model.Add<Identity>(), "left");
  model.SetName(model.Add<Identity>(), "right");
  model.SetName(model.Add<Identity>(), "sum");
  model.Connect("in", "left");
  model.Connect("in", "right");
  model.Connect("left", "sum");
  model.Connect("right", "sum");
  model.SetConnection("sum", ADDITION);

  arma::mat input = arma::ones(10);
  arma::mat expectedOutput = input * 2;
  arma::mat output;

  model.Forward(input, output);
  CheckMatrices(output, expectedOutput);
}

TEST_CASE("DAGNetworkLayerNamesCopyMoveTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  model.InputDimensions() = { 6 };
  model.SetName(model.Add<Linear>(4), "fc1");
  model.SetName(model.Add<Linear>(2), "fc2");
  model.Connect("fc1", "fc2");

  DAGNetwork<> copied(model);
  REQUIRE(copied.LayerId("fc1") == 0);
  REQUIRE(copied.LayerId("fc2") == 1);

  copied.SetName(0, "changed");
  REQUIRE(model.LayerId("fc1") == 0);
  REQUIRE_THROWS_AS(model.LayerId("changed"), std::logic_error);

  DAGNetwork<> assigned;
  assigned = model;
  REQUIRE(assigned.LayerId("fc2") == 1);

  DAGNetwork<> moved(std::move(copied));
  REQUIRE(moved.LayerId("changed") == 0);
  REQUIRE(moved.LayerId("fc2") == 1);

  DAGNetwork<> moveAssigned;
  moveAssigned = std::move(assigned);
  REQUIRE(moveAssigned.LayerId("fc1") == 0);

  arma::mat input = arma::randu<arma::mat>(6, 3);
  arma::mat output;
  moveAssigned.Predict(input, output);
  REQUIRE(output.n_rows == 2);
  REQUIRE(output.n_cols == 3);
}

TEST_CASE("DAGNetworkLayerNamesSerializationTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  model.InputDimensions() = { 6 };
  model.SetName(model.Add<Linear>(4), "fc1");
  model.SetName(model.Add<Sigmoid>(), "act");
  model.SetName(model.Add<Linear>(2), "fc2");
  model.Connect("fc1", "act");
  model.Connect("act", "fc2");

  arma::mat input = arma::randu<arma::mat>(6, 5);
  arma::mat output;
  model.Predict(input, output);

  DAGNetwork<> xmlModel, jsonModel, binaryModel;
  xmlModel.SetName(xmlModel.Add<Linear>(10), "removed");

  SerializeObjectAll(model, xmlModel, jsonModel, binaryModel);

  REQUIRE_THROWS_AS(xmlModel.LayerId("removed"), std::logic_error);
  for (DAGNetwork<>* m : { &xmlModel, &jsonModel, &binaryModel })
  {
    REQUIRE(m->LayerId("fc1") == 0);
    REQUIRE(m->LayerId("act") == 1);
    REQUIRE(m->LayerId("fc2") == 2);
  }

  arma::mat xmlOutput, jsonOutput, binaryOutput;
  xmlModel.Predict(input, xmlOutput);
  jsonModel.Predict(input, jsonOutput);
  binaryModel.Predict(input, binaryOutput);
  CheckMatrices(output, xmlOutput, jsonOutput, binaryOutput);
}

TEST_CASE("DAGNetworkLayerNamesOldVersionTest", "[DAGNetworkTest]")
{
  DAGNetwork<> model;
  model.InputDimensions() = { 6 };
  model.SetName(model.Add<Linear>(4), "fc1");
  model.SetName(model.Add<Linear>(2), "fc2");
  model.Connect("fc1", "fc2");

  arma::mat input = arma::randu<arma::mat>(6, 5);
  arma::mat output, newOutput;
  model.Predict(input, output);

  DAGNetwork<> newModel;
  newModel.SetName(newModel.Add<Linear>(3), "stale");

  // Use the version 0 layout, which has no layer names.
  std::stringstream stream;
  {
    cereal::BinaryOutputArchive ar(stream);
    model.serialize(ar, 0);
  }
  {
    cereal::BinaryInputArchive ar(stream);
    newModel.serialize(ar, 0);
  }

  REQUIRE_THROWS_AS(newModel.LayerId("stale"), std::logic_error);
  REQUIRE_THROWS_AS(newModel.LayerId("fc1"), std::logic_error);
  REQUIRE(newModel.LayerName(0) == "");

  newModel.Predict(input, newOutput);
  CheckMatrices(output, newOutput);
}
