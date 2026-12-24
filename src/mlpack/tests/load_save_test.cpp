/**
 * @file tests/load_save_test.cpp
 * @author Ryan Curtin
 *
 * Tests for Load() and Save().
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#include <sstream>

#include <mlpack/core.hpp>
#include "catch.hpp"
#include "test_catch_tools.hpp"

using namespace mlpack;
using namespace std;

/**
 * Make sure failure occurs when no extension given.
 */
TEST_CASE("NoExtensionLoad", "[LoadSaveTest][tiny]")
{
  arma::mat out;
  REQUIRE(Load("noextension", out) == false);
}

/**
 * Make sure failure occurs when no extension given.
 */
TEST_CASE("NoExtensionSave", "[LoadSaveTest][tiny]")
{
  arma::mat out;
  REQUIRE(Save("noextension", out) == false);
}

/**
 * Make sure load fails if the file does not exist.
 */
TEST_CASE("NotExistLoad", "[LoadSaveTest][tiny]")
{
  arma::mat out;
  REQUIRE(Load("nonexistentfile_______________.csv", out) == false);
}

/**
 * Make sure load fails if the file extension is wrong in automatic detection mode.
 */
TEST_CASE("WrongExtensionWrongLoad", "[LoadSaveTest][tiny]")
{
  // Try to load arma::arma_binary file with ".csv" extension
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.csv", arma::arma_binary) == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.csv", test) == false);

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure load is successful even if the file extension is wrong when file type is specified.
 */
TEST_CASE("WrongExtensionCorrectLoad", "[LoadSaveTest][tiny]")
{
  // Try to load arma::arma_binary file with ".csv" extension
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.csv", arma::arma_binary) == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.csv", test, ArmaBin)
      == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; i++)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-3));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure a CSV is loaded correctly.
 */
TEST_CASE("LoadCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 2, 3, 4" << endl;
  f << "5, 6, 7, 8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure a TSV is loaded correctly to a sparse matrix.
 */
TEST_CASE("LoadSparseTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_sparse_file.tsv", fstream::out);

  f << "1\t2\t0.1" << endl;
  f << "2\t3\t0.2" << endl;
  f << "3\t4\t0.3" << endl;
  f << "4\t5\t0.4" << endl;
  f << "5\t6\t0.5" << endl;
  f << "6\t7\t0.6" << endl;
  f << "7\t8\t0.7" << endl;

  f.close();

  arma::sp_mat test;

  REQUIRE(Load(
      "test_sparse_file.tsv", test, Fatal + NoTranspose) == true);

  REQUIRE(test.n_rows == 8);
  REQUIRE(test.n_cols == 9);

  arma::sp_mat::const_iterator it = test.begin();
  arma::sp_mat::const_iterator it_end = test.end();

  double temp = 0.1;
  for (int i = 0; it != it_end; ++it, temp += 0.1, ++i)
  {
    REQUIRE((double)(*it) == Approx(temp).epsilon(1e-7));
    REQUIRE((int)(it.row()) == i + 1);
    REQUIRE((int)it.col() == i + 2);
  }
  // Remove the file.
  remove("test_sparse_file.tsv");
}

/**
 * Make sure a CSV in text format is loaded correctly to a sparse matrix.
 */
TEST_CASE("LoadSparseTXTTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_sparse_file.txt", fstream::out);

  f << "1 2 0.1" << endl;
  f << "2 3 0.2" << endl;
  f << "3 4 0.3" << endl;
  f << "4 5 0.4" << endl;
  f << "5 6 0.5" << endl;
  f << "6 7 0.6" << endl;
  f << "7 8 0.7" << endl;

  f.close();

  arma::sp_mat test;

  REQUIRE(Load("test_sparse_file.txt", test, Fatal + NoTranspose)
      == true);

  REQUIRE(test.n_rows == 8);
  REQUIRE(test.n_cols == 9);

  arma::sp_mat::const_iterator it = test.begin();
  arma::sp_mat::const_iterator it_end = test.end();

  double temp = 0.1;
  for (int i = 0; it != it_end; ++it, temp += 0.1, ++i)
  {
    REQUIRE((double) (*it) == Approx(temp).epsilon(1e-7));
    REQUIRE((int) (it.row()) == i + 1);
    REQUIRE((int) it.col() == i + 2);
  }
  // Remove the file.
  remove("test_sparse_file.txt");
}

/**
 * Make sure sparse coordinate list autodetection works.
 */
TEST_CASE("LoadSparseAutodetectTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 3, 4.0" << endl;
  f << "2, 4, 5.0" << endl;
  f << "3, 6, -3.0" << endl;

  f.close();

  arma::sp_mat test;

  REQUIRE(Load("test_file.csv", test, Fatal + Transpose)
      == true);

  REQUIRE(test.n_rows == 7);
  REQUIRE(test.n_cols == 4);

  REQUIRE(test.at(3, 1) == Approx(4.0));
  REQUIRE(test.at(4, 2) == Approx(5.0));
  REQUIRE(test.at(6, 3) == Approx(-3.0));

  remove("test_file.csv");
}

/**
 * Make sure sparse coordinate list autodetection fails when the number of
 * columns is wrong.
 */
TEST_CASE("LoadSparseAutodetectNotCoordinateListTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 0, 0, 4" << endl;
  f << "0, 1, 0, 3" << endl;
  f << "1, 0, 0, 0" << endl;

  f.close();

  arma::sp_mat test;

  REQUIRE(Load("test_file.csv", test, Fatal + Transpose) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 3);

  REQUIRE(test.at(0, 0) == Approx(1.0));
  REQUIRE(test.at(3, 0) == Approx(4.0));
  REQUIRE(test.at(1, 1) == Approx(1.0));
  REQUIRE(test.at(3, 1) == Approx(3.0));
  REQUIRE(test.at(0, 2) == Approx(1.0));

  remove("test_file.csv");
}

/**
 * Make sure a TSV is loaded correctly even when it is specified as a .csv.
 */
TEST_CASE("LoadTSVAutodetectCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Test TSV loading with .tsv extension.
 */
TEST_CASE("LoadTSVExtensionTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.tsv", fstream::out);

  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.tsv", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.tsv");
}

/**
 * Test that we can manually specify the format for loading.
 */
TEST_CASE("LoadAnyExtensionFileTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.blah", fstream::out);

  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.blah", test, RawAscii));

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.blah");
}

/**
 * Make sure a CSV is saved correctly.
 */
TEST_CASE("SaveCSVTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  REQUIRE(Save("test_file.csv", test) == true);

  // Load it in and make sure it is the same.
  arma::mat test2;
  REQUIRE(Load("test_file.csv", test2) == true);

  REQUIRE(test2.n_rows == 4);
  REQUIRE(test2.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test2[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure a TXT is saved correctly for a sparse matrix
 */
TEST_CASE("SaveSparseTXTTest", "[LoadSaveTest][tiny]")
{
  arma::sp_mat test = "0.1 0 0 0;"
                      "0 0.2 0 0;"
                      "0 0 0.3 0;"
                      "0 0 0 0.4;";

  REQUIRE(Save("test_sparse_file.txt", test,
        Fatal + Transpose) == true);

  // Load it in and make sure it is the same.
  arma::sp_mat test2;
  REQUIRE(Load("test_sparse_file.txt", test2,
        Fatal + Transpose) == true);

  REQUIRE(test2.n_rows == 4);
  REQUIRE(test2.n_cols == 4);

  arma::sp_mat::const_iterator it = test2.begin();
  arma::sp_mat::const_iterator it_end = test2.end();

  double temp = 0.1;
  for (int i = 0; it != it_end; ++it, temp += 0.1, ++i)
  {
    double val = (*it);
    REQUIRE(val == Approx(temp).epsilon(1e-7));
    REQUIRE((int)(it.row()) == i);
    REQUIRE((int)it.col() == i);
  }

  // Remove the file.
  remove("test_sparse_file.txt");
}

/**
 * Make sure a Sparse Matrix is saved and loaded correctly in binary format
 */
TEST_CASE("SaveSparseBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::sp_mat test = "0.1 0 0 0;"
                      "0 0.2 0 0;"
                      "0 0 0.3 0;"
                      "0 0 0 0.4;";

  REQUIRE(Save("test_sparse_file.bin", test, Fatal + NoTranspose)
      == true);

  // Load it in and make sure it is the same.
  arma::sp_mat test2;
  REQUIRE(Load("test_sparse_file.bin", test2, Fatal + NoTranspose)
      == true);

  REQUIRE(test2.n_rows == 4);
  REQUIRE(test2.n_cols == 4);

  arma::sp_mat::const_iterator it = test2.begin();
  arma::sp_mat::const_iterator it_end = test2.end();

  double temp = 0.1;
  for (int i = 0; it != it_end; ++it, temp += 0.1, ++i)
  {
    double val = (*it);
    REQUIRE(val == Approx(temp).epsilon(1e-7));
    REQUIRE((int) (it.row()) == i);
    REQUIRE((int) it.col() == i);
  }

  // Remove the file.
  remove("test_sparse_file.bin");
}

/**
 * Make sure CSVs can be loaded in transposed form.
 */
TEST_CASE("LoadTransposedCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 2, 3, 4" << endl;
  f << "5, 6, 7, 8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_cols == 2);
  REQUIRE(test.n_rows == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure ColVec can be loaded.
 */
TEST_CASE("LoadColVecCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  for (size_t i = 0; i < 8; ++i)
    f << i << endl;

  f.close();

  arma::colvec test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_cols == 1);
  REQUIRE(test.n_rows == 8);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) i).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure we can load a transposed column vector.
 */
TEST_CASE("LoadColVecTransposedCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  for (size_t i = 0; i < 8; ++i)
    f << i << ", ";
  f << "8" << endl;
  f.close();

  arma::colvec test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_cols == 1);
  REQUIRE(test.n_rows == 9);

  for (size_t i = 0; i < 9; ++i)
    REQUIRE(test[i] == Approx((double) i).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure besides numeric data "quoted strings" or
 * 'quoted strings' in csv files are loaded correctly.
 */
TEST_CASE("LoadQuotedStringInCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1,field 2,field 3" << endl;
  f << "2,\"field 2, with comma\",field 3" << endl;
  f << "3,field 2 with \"embedded quote\",field 3" << endl;
  f << "4, field 2 with embedded \\ ,field 3" << endl;
  f << "5, ,field 3" << endl;

  f.close();

  std::vector<std::string> elements;
  elements.push_back("field 2");
  elements.push_back("\"field 2, with comma\"");
  elements.push_back("field 2 with \"embedded quote\"");
  elements.push_back("field 2 with embedded \\");
  elements.push_back("");

  arma::mat test;
  TextOptions opts = Categorical;
  REQUIRE(Load("test_file.csv", test, opts) == true);

  REQUIRE(test.n_rows == 3);
  REQUIRE(test.n_cols == 5);
  REQUIRE(opts.DatasetInfo().Dimensionality() == 3);

  // Check each element for equality/ closeness.
  for (size_t i = 0; i < 5; ++i)
    REQUIRE(test.at(0, i) == Approx((double) (i + 1)).epsilon(1e-7));

  for (size_t i = 0; i < 5; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(1, i), 1, 0)
        == elements[i]);

  for (size_t i = 0; i < 5; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(2, i), 2, 0) == "field 3");

  // Clear the vector to free the space.
  elements.clear();
  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure besides numeric data "quoted strings" or
 * 'quoted strings' in txt files are loaded correctly.
 */
TEST_CASE("LoadQuotedStringInTXTTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.txt", fstream::out);

  f << "1 field2 field3" << endl;
  f << "2 \"field 2 with space\" field3" << endl;

  f.close();

  std::vector<std::string> elements;
  elements.push_back("field2");
  elements.push_back("\"field 2 with space\"");

  arma::mat test;
  TextOptions opts = Categorical;
  REQUIRE(Load("test_file.txt", test, opts) == true);

  REQUIRE(test.n_rows == 3);
  REQUIRE(test.n_cols == 2);
  REQUIRE(opts.DatasetInfo().Dimensionality() == 3);

  // Check each element for equality/ closeness.
  for (size_t i = 0; i < 2; ++i)
    REQUIRE(test.at(0, i) == Approx((double) (i + 1)).epsilon(1e-7));

  for (size_t i = 0; i < 2; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(1, i), 1, 0)
        == elements[i]);

  for (size_t i = 0; i < 2; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(2, i), 2, 0) == "field3");

  // Clear the vector to free the space.
  elements.clear();
  // Remove the file.
  remove("test_file.txt");
}

/**
 * Make sure besides numeric data "quoted strings" or
 * 'quoted strings' in tsv files are loaded correctly.
 */
TEST_CASE("LoadQuotedStringInTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.tsv", fstream::out);

  f << "1\tfield 2\tfield 3" << endl;
  f << "2\t\"field 2\t with tab\"\tfield 3" << endl;
  f << "3\tfield 2 with \"embedded quote\"\tfield 3" << endl;
  f << "4\t field 2 with embedded \\ \tfield 3" << endl;
  f << "5\t \tfield 3" << endl;

  f.close();

  std::vector<std::string> elements;
  elements.push_back("field 2");
  elements.push_back("\"field 2\t with tab\"");
  elements.push_back("field 2 with \"embedded quote\"");
  elements.push_back("field 2 with embedded \\");
  elements.push_back("");

  arma::mat test;
  TextOptions opts = Categorical;

  REQUIRE(Load("test_file.tsv", test, opts) == true);

  REQUIRE(test.n_rows == 3);
  REQUIRE(test.n_cols == 5);
  REQUIRE(opts.DatasetInfo().Dimensionality() == 3);

  // Check each element for equality/ closeness.
  for (size_t i = 0; i < 5; ++i)
    REQUIRE(test.at(0, i) == Approx((double) (i + 1)).epsilon(1e-7));

  for (size_t i = 0; i < 5; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(1, i), 1, 0)
        == elements[i]);

  for (size_t i = 0; i < 5; ++i)
    REQUIRE(opts.DatasetInfo().UnmapString(test.at(2, i), 2, 0) == "field 3");

  // Clear the vector to free the space.
  elements.clear();
  // Remove the file.
  remove("test_file.tsv");
}

/**
 * Make sure Load() throws an exception when trying to load a matrix into a
 * colvec or rowvec.
 */
TEST_CASE("LoadMatinVec", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 2" << endl;
  f << "3, 4" << endl;

  f.close();

  /**
   * Log::Fatal will be called when the matrix is not of the right size.
   */
  arma::vec coltest;
  REQUIRE_THROWS_AS(Load("test_file.csv", coltest, Fatal + Transpose),
      std::runtime_error);

  arma::rowvec rowtest;
  REQUIRE_THROWS_AS(Load("test_file.csv", rowtest, Fatal + Transpose),
      std::runtime_error);

  remove("test_file.csv");
}

/**
 * Make sure that rowvecs can be loaded successfully.
 */
TEST_CASE("LoadRowVecCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  for (size_t i = 0; i < 7; ++i)
    f << i << ", ";
  f << "7";
  f << endl;

  f.close();

  arma::rowvec test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_cols == 8);
  REQUIRE(test.n_rows == 1);

  for (size_t i = 0; i < 8 ; ++i)
    REQUIRE(test[i] == Approx((double) i).epsilon(1e-7));

  remove("test_file.csv");
}

/**
 * Make sure that we can load transposed row vectors.
 */
TEST_CASE("LoadRowVecTransposedCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  for (size_t i = 0; i < 8; ++i)
    f << i << endl;

  f.close();

  arma::rowvec test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_rows == 1);
  REQUIRE(test.n_cols == 8);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) i).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure TSVs can be loaded in transposed form.
 */
TEST_CASE("LoadTransposedTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.csv", test) == true);

  REQUIRE(test.n_cols == 2);
  REQUIRE(test.n_rows == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Check TSV loading with .tsv extension.
 */
TEST_CASE("LoadTransposedTSVExtensionTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.tsv", fstream::out);

  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.tsv", test) == true);

  REQUIRE(test.n_cols == 2);
  REQUIRE(test.n_rows == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.tsv");
}

/**
 * Make sure CSVs can be loaded in non-transposed form.
 */
TEST_CASE("LoadNonTransposedCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.csv", fstream::out);

  f << "1, 3, 5, 7" << endl;
  f << "2, 4, 6, 8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.csv", test, NoFatal + NoTranspose) == true);

  REQUIRE(test.n_cols == 4);
  REQUIRE(test.n_rows == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure CSVs can be saved in non-transposed form.
 */
TEST_CASE("SaveNonTransposedCSVTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 2;"
                   "3 4;"
                   "5 6;"
                   "7 8;";

  REQUIRE(Save("test_file.csv", test, NoFatal + NoTranspose) == true);

  // Load it in and make sure it is in the same.
  arma::mat test2;
  REQUIRE(Load("test_file.csv", test2, NoFatal + NoTranspose) == true);

  REQUIRE(test2.n_rows == 4);
  REQUIRE(test2.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx(test2[i]).epsilon(1e-7));

  // Remove the file.
  remove("test_file.csv");
}

/**
 * Make sure arma_ascii is loaded correctly.
 */
TEST_CASE("LoadArmaASCIITest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.txt", arma::arma_ascii));

  REQUIRE(Load("test_file.txt", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.txt");
}

/**
 * Make sure a CSV is saved correctly.
 */
TEST_CASE("SaveArmaASCIITest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  REQUIRE(Save("test_file.txt", test) == true);

  // Load it in and make sure it is the same.
  REQUIRE(Load("test_file.txt", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.txt");
}

/**
 * Make sure raw_ascii is loaded correctly.
 */
TEST_CASE("LoadRawASCIITest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.txt", fstream::out);

  f << "1 2 3 4" << endl;
  f << "5 6 7 8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.txt", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.txt");
}

/**
 * Make sure CSV is loaded correctly as .txt.
 */
TEST_CASE("LoadCSVTxtTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test_file.txt", fstream::out);

  f << "1, 2, 3, 4" << endl;
  f << "5, 6, 7, 8" << endl;

  f.close();

  arma::mat test;
  REQUIRE(Load("test_file.txt", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.txt");
}

/**
 * Make sure arma_binary is loaded correctly.
 */
TEST_CASE("LoadArmaBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.bin", arma::arma_binary)
      == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.bin", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.bin");
}

/**
 * Make sure arma_binary is saved correctly.
 */
TEST_CASE("SaveArmaBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  REQUIRE(Save("test_file.bin", test) == true);

  REQUIRE(Load("test_file.bin", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.bin");
}

/**
 * Make sure that we can manually specify the format.
 */
TEST_CASE("SaveArmaBinaryArbitraryExtensionTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  REQUIRE(Save("test_file.blerp.blah", test, ArmaBin) == true);

  REQUIRE(Load("test_file.blerp.blah", test, ArmaBin) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.blerp.blah");
}

/**
 * Make sure raw_binary is loaded correctly.
 */
TEST_CASE("LoadRawBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 2;"
                   "3 4;"
                   "5 6;"
                   "7 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.bin", arma::raw_binary)
      == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.bin", test) == true);

  REQUIRE(test.n_rows == 1);
  REQUIRE(test.n_cols == 8);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.bin");
}

/**
 * Make sure load as PGM is successful.
 */
TEST_CASE("LoadPGMBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.pgm", arma::pgm_binary)
      == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.pgm", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.pgm");
}

/**
 * Make sure save as PGM is successful.
 */
TEST_CASE("SavePGMBinaryTest", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";

  REQUIRE(Save("test_file.pgm", test) == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.pgm", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Remove the file.
  remove("test_file.pgm");
}

#if defined(ARMA_USE_HDF5)
/**
 * Make sure load as HDF5 is successful.
 */
TEST_CASE("LoadHDF5Test", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";
  arma::mat testTrans = trans(test);
  REQUIRE(testTrans.save("test_file.h5", arma::hdf5_binary)
      == true);
  REQUIRE(testTrans.save("test_file.hdf5", arma::hdf5_binary)
      == true);
  REQUIRE(testTrans.save("test_file.hdf", arma::hdf5_binary)
      == true);
  REQUIRE(testTrans.save("test_file.he5", arma::hdf5_binary)
      == true);

  // Now reload through our interface.
  REQUIRE(Load("test_file.h5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Make sure the other extensions work too.
  REQUIRE(Load("test_file.hdf5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  REQUIRE(Load("test_file.hdf", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  REQUIRE(Load("test_file.he5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  remove("test_file.h5");
  remove("test_file.hdf");
  remove("test_file.hdf5");
  remove("test_file.he5");
}

/**
 * Make sure save as HDF5 is successful.
 */
TEST_CASE("SaveHDF5Test", "[LoadSaveTest][tiny]")
{
  arma::mat test = "1 5;"
                   "2 6;"
                   "3 7;"
                   "4 8;";
  REQUIRE(Save("test_file.h5", test) == true);
  REQUIRE(Save("test_file.hdf5", test) == true);
  REQUIRE(Save("test_file.hdf", test) == true);
  REQUIRE(Save("test_file.he5", test) == true);

  // Now load them all and verify they were saved okay.
  REQUIRE(Load("test_file.h5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  // Make sure the other extensions work too.
  REQUIRE(Load("test_file.hdf5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  REQUIRE(Load("test_file.hdf", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  REQUIRE(Load("test_file.he5", test) == true);

  REQUIRE(test.n_rows == 4);
  REQUIRE(test.n_cols == 2);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(test[i] == Approx((double) (i + 1)).epsilon(1e-7));

  remove("test_file.h5");
  remove("test_file.hdf");
  remove("test_file.hdf5");
  remove("test_file.he5");
}

#endif

/**
 * Test normalization of labels.
 */
TEST_CASE("NormalizeLabelSmallDatasetTest", "[LoadSaveTest][tiny]")
{
  arma::irowvec labels("-1 1 1 -1 -1 -1 1 1");
  arma::Row<size_t> newLabels;
  arma::ivec mappings;

  NormalizeLabels(labels, newLabels, mappings);

  REQUIRE(mappings[0] == -1);
  REQUIRE(mappings[1] == 1);

  REQUIRE(newLabels[0] == 0);
  REQUIRE(newLabels[1] == 1);
  REQUIRE(newLabels[2] == 1);
  REQUIRE(newLabels[3] == 0);
  REQUIRE(newLabels[4] == 0);
  REQUIRE(newLabels[5] == 0);
  REQUIRE(newLabels[6] == 1);
  REQUIRE(newLabels[7] == 1);

  arma::irowvec revertedLabels;

  RevertLabels(newLabels, mappings, revertedLabels);

  for (size_t i = 0; i < labels.n_elem; ++i)
    REQUIRE(labels[i] == revertedLabels[i]);
}

/**
 * Harder label normalization test.
 */
TEST_CASE("NormalizeLabelTest", "[LoadSaveTest][tiny]")
{
  arma::rowvec randLabels(5000);
  for (size_t i = 0; i < 5000; ++i)
    randLabels[i] = RandInt(-50, 50);
  randLabels[0] = 0.65; // Hey, doubles work too!

  arma::Row<size_t> newLabels;
  arma::vec mappings;

  NormalizeLabels(randLabels, newLabels, mappings);

  // Now map them back and ensure they are right.
  arma::rowvec revertedLabels(5000);
  RevertLabels(newLabels, mappings, revertedLabels);

  for (size_t i = 0; i < 5000; ++i)
    REQUIRE(randLabels[i] == revertedLabels[i]);
}

// Test structures.
class TestInner
{
 public:
  TestInner(char c, const string& s) : c(c), s(s) { }

  template<typename Archive>
  void serialize(Archive& ar, const unsigned int /* version */)
  {
    ar(CEREAL_NVP(c));
    ar(CEREAL_NVP(s));
  }

  // Public members for testing.
  char c;
  string s;
};

class Test
{
 public:
  Test(int x, int y) : x(x), y(y), ina('a', "hello"), inb('b', "goodbye") { }

  template<typename Archive>
  void serialize(Archive& ar, const unsigned int /* version */)
  {
    ar(CEREAL_NVP(x));
    ar(CEREAL_NVP(y));
    ar(CEREAL_NVP(ina));
    ar(CEREAL_NVP(inb));
  }

  // Public members for testing.
  int x;
  int y;
  TestInner ina;
  TestInner inb;
};

/**
 * Make sure we can load and save.
 *
 * Make sure to remove this one when releasing mlpack 5.0.0
 */
TEST_CASE("LoadBinaryTest", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.bin", x, NoFatal + BIN) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.bin", y, NoFatal + BIN) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadBinaryTestOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  DataOptions opts;
  opts.Format() = FileType::BIN;
  opts.Fatal() = false;

  REQUIRE(Save("test.bin", x, opts) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.bin", y, opts) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadBinaryTestInOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.bin", x, NoFatal + BIN) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.bin", y, NoFatal + BIN) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadAutoDetectTestInOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.bin", x, NoFatal + AutoDetect) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.bin", y, NoFatal + AutoDetect) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);

  REQUIRE(Save("test.xml", x, NoFatal + AutoDetect) == true);
  REQUIRE(Load("test.xml", y, NoFatal + AutoDetect) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);

  REQUIRE(Save("test.JSON", x, NoFatal + AutoDetect) == true);
  REQUIRE(Load("test.JSON", y, NoFatal + AutoDetect) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadBinaryTestBadOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE_THROWS_AS(Save("test.bin", x, NoFatal + BIN + CSV),
      std::invalid_argument);

  REQUIRE(Save("test.bin", x, NoFatal + BIN) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE_THROWS_AS(Load("test.bin", y, NoFatal + BIN + HDF5),
      std::invalid_argument);
}

/**
 * Make sure we can load and save.
 *
 * Make sure to remove this one when releasing mlpack 5.0.0
 */
TEST_CASE("LoadXMLTest", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.xml", x, NoFatal + XML) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.xml", y, NoFatal + XML) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadXMLTestOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  DataOptions opts;
  opts.Fatal() = false;
  opts.Format() = FileType::XML;
  REQUIRE(Save("test.xml", x, opts) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.xml", y, opts) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadXMLTestInOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.xml", x, NoFatal + XML) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.xml", y, NoFatal + XML) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

/**
 * Make sure we can load and save.
 */
TEST_CASE("LoadJsonTestOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);
  DataOptions opts;
  opts.Fatal() = false;
  opts.Format() = FileType::JSON;

  REQUIRE(Save("test.json", x, opts) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.json", y, opts) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

TEST_CASE("LoadJsonTestInOptions", "[LoadSaveTest][tiny]")
{
  Test x(10, 12);

  REQUIRE(Save("test.json", x, NoFatal + JSON) == true);

  // Now reload.
  Test y(11, 14);

  REQUIRE(Load("test.json", y, NoFatal + JSON) == true);

  REQUIRE(y.x == x.x);
  REQUIRE(y.y == x.y);
  REQUIRE(y.ina.c == x.ina.c);
  REQUIRE(y.ina.s == x.ina.s);
  REQUIRE(y.inb.c == x.inb.c);
  REQUIRE(y.inb.s == x.inb.s);
}

/**
 * Test DatasetInfo by making a map for a dimension.
 */
TEST_CASE("DatasetInfoTest", "[LoadSaveTest][tiny]")
{
  DatasetInfo di(100);

  // Do all types default to numeric?
  for (size_t i = 0; i < 100; ++i)
  {
    REQUIRE(di.Type(i) == Datatype::numeric);
    REQUIRE(di.NumMappings(i) == 0);
  }

  // Okay.  Add some mappings for dimension 3.
  const size_t first = di.MapString<size_t>("test_mapping_1", 3);
  const size_t second = di.MapString<size_t>("test_mapping_2", 3);
  const size_t third = di.MapString<size_t>("test_mapping_3", 3);

  REQUIRE(first == 0);
  REQUIRE(second == 1);
  REQUIRE(third == 2);

  // Now dimension 3 should be categorical.
  for (size_t i = 0; i < 100; ++i)
  {
    if (i == 3)
    {
      REQUIRE(di.Type(i) == Datatype::categorical);
      REQUIRE(di.NumMappings(i) == 3);
    }
    else
    {
      REQUIRE(di.Type(i) == Datatype::numeric);
      REQUIRE(di.NumMappings(i) == 0);
    }
  }

  // Get the mappings back.
  const string& strFirst = di.UnmapString(first, 3);
  const string& strSecond = di.UnmapString(second, 3);
  const string& strThird = di.UnmapString(third, 3);

  REQUIRE(strFirst == "test_mapping_1");
  REQUIRE(strSecond == "test_mapping_2");
  REQUIRE(strThird == "test_mapping_3");
}

/**
 * Test loading regular CSV with DatasetInfo.  Everything should be numeric.
 */
TEST_CASE("RegularCSVDatasetInfoLoad", "[LoadSaveTest][tiny]")
{
  vector<string> testFiles;
  testFiles.push_back("fake.csv");
  testFiles.push_back("german.csv");
  testFiles.push_back("iris.csv");
  testFiles.push_back("vc2.csv");
  testFiles.push_back("johnson8-4-4.csv");
  testFiles.push_back("lars_dependent_y.csv");
  testFiles.push_back("vc2_test_labels.txt");

  for (size_t i = 0; i < testFiles.size(); ++i)
  {
    arma::mat one, two;
    TextOptions opts = Categorical;

    if (!Load(testFiles[i], one))
      FAIL("Cannot load dataset");
    if (!Load(testFiles[i], two, opts))
      FAIL("Cannot load dataset");

    // Check that the matrices contain the same information.
    REQUIRE(one.n_elem == two.n_elem);
    REQUIRE(one.n_rows == two.n_rows);
    REQUIRE(one.n_cols == two.n_cols);
    for (size_t i = 0; i < one.n_elem; ++i)
    {
      if (std::abs(one[i]) < 1e-8)
        REQUIRE(two[i] == Approx(.0).margin(1e-10));
      else
        REQUIRE(one[i] == Approx(two[i]).epsilon(1e-7));
    }

    // Check that all dimensions are numeric.
    for (size_t i = 0; i < two.n_rows; ++i)
      REQUIRE(opts.DatasetInfo().Type(i) == Datatype::numeric);
  }
}

/**
 * Test non-transposed loading of regular CSVs with DatasetInfo.  Everything
 * should be numeric.
 */
TEST_CASE("NontransposedCSVDatasetInfoLoad", "[LoadSaveTest][tiny]")
{
  vector<string> testFiles;
  testFiles.push_back("fake.csv");
  testFiles.push_back("german.csv");
  testFiles.push_back("iris.csv");
  testFiles.push_back("vc2.csv");
  testFiles.push_back("johnson8-4-4.csv");
  testFiles.push_back("lars_dependent_y.csv");
  testFiles.push_back("vc2_test_labels.txt");

  for (size_t i = 0; i < testFiles.size(); ++i)
  {
    arma::mat one, two;
    TextOptions opts;
    opts.Fatal() = false;
    opts.NoTranspose() = true;
    opts.Categorical() = true;
    if (!Load(testFiles[i], one, NoFatal + NoTranspose))
      FAIL("Cannot load dataset");
    if (!Load(testFiles[i], two, opts))
      FAIL("Cannot load dataset");

    // Check that the matrices contain the same information.
    REQUIRE(one.n_elem == two.n_elem);
    REQUIRE(one.n_rows == two.n_rows);
    REQUIRE(one.n_cols == two.n_cols);
    for (size_t i = 0; i < one.n_elem; ++i)
    {
      if (std::abs(one[i]) < 1e-8)
        REQUIRE(two[i] == Approx(.0).margin(1e-10));
      else
        REQUIRE(one[i] == Approx(two[i]).epsilon(1e-7));
    }

    // Check that all dimensions are numeric.
    for (size_t i = 0; i < two.n_rows; ++i)
      REQUIRE(opts.DatasetInfo().Type(i) == Datatype::numeric);
  }
}

/**
 * Create a file with a categorical string feature, then load it.
 */
TEST_CASE("CategoricalCSVLoadTest00", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 2, hello" << endl;
  f << "3, 4, goodbye" << endl;
  f << "5, 6, coffee" << endl;
  f << "7, 8, confusion" << endl;
  f << "9, 10, hello" << endl;
  f << "11, 12, confusion" << endl;
  f << "13, 14, confusion" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts = Categorical;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 7);
  REQUIRE(matrix.n_rows == 3);

  REQUIRE(matrix(0, 0) == 1);
  REQUIRE(matrix(1, 0) == 2);
  REQUIRE(matrix(2, 0) == 0);
  REQUIRE(matrix(0, 1) == 3);
  REQUIRE(matrix(1, 1) == 4);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(0, 2) == 5);
  REQUIRE(matrix(1, 2) == 6);
  REQUIRE(matrix(2, 2) == 2);
  REQUIRE(matrix(0, 3) == 7);
  REQUIRE(matrix(1, 3) == 8);
  REQUIRE(matrix(2, 3) == 3);
  REQUIRE(matrix(0, 4) == 9);
  REQUIRE(matrix(1, 4) == 10);
  REQUIRE(matrix(2, 4) == 0);
  REQUIRE(matrix(0, 5) == 11);
  REQUIRE(matrix(1, 5) == 12);
  REQUIRE(matrix(2, 5) == 3);
  REQUIRE(matrix(0, 6) == 13);
  REQUIRE(matrix(1, 6) == 14);
  REQUIRE(matrix(2, 6) == 3);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::categorical);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("hello", 2) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("goodbye", 2) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("coffee", 2) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("confusion", 2) == 3);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 2) == "hello");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 2) == "goodbye");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 2) == "coffee");
  REQUIRE(opts.DatasetInfo().UnmapString(3, 2) == "confusion");

  remove("test.csv");
}

TEST_CASE("CategoricalCSVLoadTest01", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << " , 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts = Categorical;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 4);
  REQUIRE(matrix.n_rows == 3);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 0);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(0, 3) == 0);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(1, 3) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(2, 3) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 0) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 0) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 0) == "1");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 0) == "");

  remove("test.csv");
}

TEST_CASE("CategoricalCSVLoadTest02", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 1, 1" << endl;
  f << ", 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts = Categorical;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 4);
  REQUIRE(matrix.n_rows == 3);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 0);
  REQUIRE(matrix(0, 3) == 0);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(1, 3) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(2, 3) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 0) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 0) == 0);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 0) == "1");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 0) == "");

  remove("test.csv");
}

TEST_CASE("CategoricalCSVLoadTest03", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << ", 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts = Categorical;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 4);
  REQUIRE(matrix.n_rows == 3);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(0, 3) == 1);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(1, 3) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(2, 3) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 0) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 0) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 0) == "");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 0) == "1");

  remove("test.csv");
}

TEST_CASE("CategoricalCSVLoadTest04", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "200-DM, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts = Categorical;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 4);
  REQUIRE(matrix.n_rows == 3);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(0, 3) == 1);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(1, 3) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(2, 3) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("200-DM", 0) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 0) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 0) == "200-DM");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 0) == "1");

  remove("test.csv");
}

TEST_CASE("CategoricalNontransposedCSVLoadTest00", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 2, hello" << endl;
  f << "3, 4, goodbye" << endl;
  f << "5, 6, coffee" << endl;
  f << "7, 8, confusion" << endl;
  f << "9, 10, hello" << endl;
  f << "11, 12, 15" << endl;
  f << "13, 14, confusion" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;
  if (!Load("test.csv", matrix, opts))
      FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 3);
  REQUIRE(matrix.n_rows == 7);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 2);
  REQUIRE(matrix(1, 0) == 0);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 2);
  REQUIRE(matrix(2, 0) == 0);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 2);
  REQUIRE(matrix(3, 0) == 0);
  REQUIRE(matrix(3, 1) == 1);
  REQUIRE(matrix(3, 2) == 2);
  REQUIRE(matrix(4, 0) == 0);
  REQUIRE(matrix(4, 1) == 1);
  REQUIRE(matrix(4, 2) == 2);
  REQUIRE(matrix(5, 0) == 11);
  REQUIRE(matrix(5, 1) == 12);
  REQUIRE(matrix(5, 2) == 15);
  REQUIRE(matrix(6, 0) == 0);
  REQUIRE(matrix(6, 1) == 1);
  REQUIRE(matrix(6, 2) == 2);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(4) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(5) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(6) == Datatype::categorical);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 0) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("2", 0) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("hello", 0) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("3", 1) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("4", 1) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("goodbye", 1) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("5", 2) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("6", 2) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("coffee", 2) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("7", 3) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("8", 3) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("confusion", 3) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("9", 4) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("10", 4) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("hello", 4) == 2);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("13", 6) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("14", 6) == 1);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("confusion", 6) == 2);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 0) == "1");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 0) == "2");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 0) == "hello");
  REQUIRE(opts.DatasetInfo().UnmapString(0, 1) == "3");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 1) == "4");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 1) == "goodbye");
  REQUIRE(opts.DatasetInfo().UnmapString(0, 2) == "5");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 2) == "6");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 2) == "coffee");
  REQUIRE(opts.DatasetInfo().UnmapString(0, 3) == "7");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 3) == "8");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 3) == "confusion");
  REQUIRE(opts.DatasetInfo().UnmapString(0, 4) == "9");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 4) == "10");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 4) == "hello");
  REQUIRE(opts.DatasetInfo().UnmapString(0, 6) == "13");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 6) == "14");
  REQUIRE(opts.DatasetInfo().UnmapString(2, 6) == "confusion");

  remove("test.csv");
}

TEST_CASE("CategoricalNontransposedCSVLoadTest01", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << " , 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  if (!Load("test.csv", matrix, opts))
      FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 3);
  REQUIRE(matrix.n_rows == 4);

  REQUIRE(matrix(0, 0) == 1);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(2, 0) == 0);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(3, 0) == 1);
  REQUIRE(matrix(3, 1) == 1);
  REQUIRE(matrix(3, 2) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 2) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 2) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 2) == "");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 2) == "1");

  remove("test.csv");
}

TEST_CASE("CategoricalNontransposedCSVLoadTest02", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 1, 1" << endl;
  f << ", 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  if (!Load("test.csv", matrix, opts))
      FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 3);
  REQUIRE(matrix.n_rows == 4);

  REQUIRE(matrix(0, 0) == 1);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(1, 0) == 0);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(3, 0) == 1);
  REQUIRE(matrix(3, 1) == 1);
  REQUIRE(matrix(3, 2) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 1) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 1) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 1) == "");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 1) == "1");

  remove("test.csv");
}

TEST_CASE("CategoricalNontransposedCSVLoadTest03", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << ",  1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f << "1, 1, 1" << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  if (!Load("test.csv", matrix, opts))
      FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 3);
  REQUIRE(matrix.n_rows == 4);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(3, 0) == 1);
  REQUIRE(matrix(3, 1) == 1);
  REQUIRE(matrix(3, 2) == 1);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("", 1) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 1) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 1) == "");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 1) == "1");

  remove("test.csv");
}

TEST_CASE("CategoricalNontransposedCSVLoadTest04", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << " 200-DM ,   1  , 1  " << endl;
  f << "  1 , 1  , 1  " << endl;
  f << "  1  ,   1  ,  1  " << endl;
  f << "  1  , 1  , 1  " << endl;
  f.close();

  // Load the test CSV.
  arma::umat matrix;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  if (!Load("test.csv", matrix, opts))
    FAIL("Cannot load dataset");

  REQUIRE(matrix.n_cols == 3);
  REQUIRE(matrix.n_rows == 4);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);

  REQUIRE(matrix(0, 0) == 0);
  REQUIRE(matrix(0, 1) == 1);
  REQUIRE(matrix(0, 2) == 1);
  REQUIRE(matrix(1, 0) == 1);
  REQUIRE(matrix(1, 1) == 1);
  REQUIRE(matrix(1, 2) == 1);
  REQUIRE(matrix(2, 0) == 1);
  REQUIRE(matrix(2, 1) == 1);
  REQUIRE(matrix(2, 2) == 1);
  REQUIRE(matrix(3, 0) == 1);
  REQUIRE(matrix(3, 1) == 1);
  REQUIRE(matrix(3, 2) == 1);

  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("200-DM", 1) == 0);
  REQUIRE(opts.DatasetInfo().MapString<arma::uword>("1", 1) == 1);

  REQUIRE(opts.DatasetInfo().UnmapString(0, 1) == "200-DM");
  REQUIRE(opts.DatasetInfo().UnmapString(1, 1) == "1");

  remove("test.csv");
}

/**
 * A harder test CSV based on the concerns in #658.
 */
TEST_CASE("HarderKeonTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a,, 13,\t, 0" << endl;
  f << "b, 3, 14, hello,1" << endl;
  f << "b, 4, 15, , 2" << endl;
  f << ", 5, 16, ," << endl;
  f.close();

  // Load transposed.
  arma::mat dataset;
  TextOptions opts = Categorical;

  if (!Load("test.csv", dataset, opts))
    FAIL("Cannot load dataset");

  REQUIRE(dataset.n_rows == 5);
  REQUIRE(dataset.n_cols == 4);

  REQUIRE(opts.DatasetInfo().Dimensionality() == 5);
  REQUIRE(opts.DatasetInfo().NumMappings(0) == 3);
  REQUIRE(opts.DatasetInfo().NumMappings(1) == 4);
  REQUIRE(opts.DatasetInfo().NumMappings(2) == 0);
  REQUIRE(opts.DatasetInfo().NumMappings(3) == 2); // \t and "" are equivalent.
  REQUIRE(opts.DatasetInfo().NumMappings(4) == 4);

  // Now load non-transposed.
  TextOptions ntOpts;
  ntOpts.Categorical() = true;
  ntOpts.NoTranspose() = true;
  ntOpts.Fatal() = false;

  if (!Load("test.csv", dataset, ntOpts))
    FAIL("Cannot load dataset");

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 5);

  REQUIRE(ntOpts.DatasetInfo().Dimensionality() == 4);
  REQUIRE(ntOpts.DatasetInfo().NumMappings(0) == 4);
  REQUIRE(ntOpts.DatasetInfo().NumMappings(1) == 5);
  REQUIRE(ntOpts.DatasetInfo().NumMappings(2) == 5);
  REQUIRE(ntOpts.DatasetInfo().NumMappings(3) == 3);

  remove("test.csv");
}

/**
 * A simple ARFF load test.  Two attributes, both numeric.
 */
TEST_CASE("SimpleARFFTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << endl;
  f << "@attribute one NUMERIC" << endl;
  f << "@attribute two NUMERIC" << endl;
  f << endl;
  f << "@data" << endl;
  f << "1, 2" << endl;
  f << "3, 4" << endl;
  f << "5, 6" << endl;
  f << "7, 8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  if (!Load("test.arff", dataset, opts))
    FAIL("Cannot load dataset");

  REQUIRE(opts.DatasetInfo().Dimensionality() == 2);
  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);

  REQUIRE(dataset.n_rows == 2);
  REQUIRE(dataset.n_cols == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(dataset[i] == Approx(double(i + 1)).epsilon(1e-7));

  remove("test.arff");
}

/**
 * Another simple ARFF load test.  Three attributes, two categorical, one
 * numeric.
 */
TEST_CASE("SimpleARFFCategoricalTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << endl;
  f << "@attribute one STRING" << endl;
  f << "@attribute two REAL" << endl;
  f << endl;
  f << "@attribute three STRING" << endl;
  f << endl;
  f << "% a comment line " << endl;
  f << endl;
  f << "@data" << endl;
  f << "hello, 1, moo" << endl;
  f << "cheese, 2.34, goodbye" << endl;
  f << "seven, 1.03e+5, moo" << endl;
  f << "hello, -1.3, goodbye" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  if (!Load("test.arff", dataset, opts))
    FAIL("Cannot load dataset");

  REQUIRE(opts.DatasetInfo().Dimensionality() == 3);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().NumMappings(0) == 3);
  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().NumMappings(2) == 2);

  REQUIRE(dataset.n_rows == 3);
  REQUIRE(dataset.n_cols == 4);

  // The first dimension must all be different (except the ones that are the
  // same).
  REQUIRE(dataset(0, 0) == dataset(0, 3));
  REQUIRE(dataset(0, 0) != dataset(0, 1));
  REQUIRE(dataset(0, 1) != dataset(0, 2));
  REQUIRE(dataset(0, 2) != dataset(0, 0));

  REQUIRE(dataset(1, 0) == Approx(1.0).epsilon(1e-7));
  REQUIRE(dataset(1, 1) == Approx(2.34).epsilon(1e-7));
  REQUIRE(dataset(1, 2) == Approx(1.03e5).epsilon(1e-7));
  REQUIRE(dataset(1, 3) == Approx(-1.3).epsilon(1e-7));

  REQUIRE(dataset(2, 0) == dataset(2, 2));
  REQUIRE(dataset(2, 1) == dataset(2, 3));
  REQUIRE(dataset(2, 0) != dataset(2, 1));

  remove("test.arff");
}

/**
 * A harder ARFF test, where we have each type of supported value, and some
 * random whitespace too.
 */
TEST_CASE("HarderARFFTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation    \t test" << endl;
  f << endl;
  f << endl;
  f << "@attribute @@@@flfl numeric" << endl;
  f << endl;
  f << "% comment" << endl;
  f << "@attribute \"hello world\" string" << endl;
  f << "@attribute 12345 integer" << endl;
  f << "@attribute real real" << endl;
  f << "@attribute \"blah blah blah     \t \" numeric % comment" << endl;
  f << "% comment" << endl;
  f << "@data" << endl;
  f << "1, one, 3, 4.5, 6" << endl;
  f << "2, two, 4, 5.5, 7 % comment" << endl;
  f << "3, \"three five, six\", 5, 6.5, 8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  if (!Load("test.arff", dataset, opts))
    FAIL("Cannot load dataset");

  REQUIRE(opts.DatasetInfo().Dimensionality() == 5);

  REQUIRE(opts.DatasetInfo().Type(0) == Datatype::numeric);

  REQUIRE(opts.DatasetInfo().Type(1) == Datatype::categorical);
  REQUIRE(opts.DatasetInfo().NumMappings(1) == 3);

  REQUIRE(opts.DatasetInfo().Type(2) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(3) == Datatype::numeric);
  REQUIRE(opts.DatasetInfo().Type(4) == Datatype::numeric);

  REQUIRE(dataset.n_rows == 5);
  REQUIRE(dataset.n_cols == 3);

  REQUIRE(dataset(0, 0) == Approx(1.0).epsilon(1e-7));
  REQUIRE(dataset(0, 1) == Approx(2.0).epsilon(1e-7));
  REQUIRE(dataset(0, 2) == Approx(3.0).epsilon(1e-7));

  REQUIRE(dataset(1, 0) != dataset(1, 1));
  REQUIRE(dataset(1, 1) != dataset(1, 2));
  REQUIRE(dataset(1, 0) != dataset(1, 2));

  REQUIRE(dataset(2, 0) == Approx(3.0).epsilon(1e-7));
  REQUIRE(dataset(2, 1) == Approx(4.0).epsilon(1e-7));
  REQUIRE(dataset(2, 2) == Approx(5.0).epsilon(1e-7));

  REQUIRE(dataset(3, 0) == Approx(4.5).epsilon(1e-7));
  REQUIRE(dataset(3, 1) == Approx(5.5).epsilon(1e-7));
  REQUIRE(dataset(3, 2) == Approx(6.5).epsilon(1e-7));

  REQUIRE(dataset(4, 0) == Approx(6.0).epsilon(1e-7));
  REQUIRE(dataset(4, 1) == Approx(7.0).epsilon(1e-7));
  REQUIRE(dataset(4, 2) == Approx(8.0).epsilon(1e-7));

  remove("test.arff");
}

/**
 * If we pass a bad DatasetInfo, it should throw.
 */
TEST_CASE("BadDatasetInfoARFFTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation    \t test" << endl;
  f << endl;
  f << endl;
  f << "@attribute @@@@flfl numeric" << endl;
  f << endl;
  f << "% comment" << endl;
  f << "@attribute \"hello world\" string" << endl;
  f << "@attribute 12345 integer" << endl;
  f << "@attribute real real" << endl;
  f << "@attribute \"blah blah blah     \t \" numeric % comment" << endl;
  f << "% comment" << endl;
  f << "@data" << endl;
  f << "1, one, 3, 4.5, 6" << endl;
  f << "2, two, 4, 5.5, 7 % comment" << endl;
  f << "3, \"three five, six\", 5, 6.5, 8" << endl;
  f.close();

  arma::mat dataset;
  DatasetInfo info(6);

  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info, true, true));

  remove("test.arff");
}

/**
 * If file is not found, it should throw.
 */
TEST_CASE("NonExistentFileARFFTest", "[LoadSaveTest][tiny]")
{
  arma::mat dataset;
  DatasetInfo info;

  REQUIRE_THROWS(LoadARFF("nonexistentfile.arff", dataset, info, true, true));
}

/**
 * An @attribute declaration without a name and a type should be rejected.
 */
TEST_CASE("ARFFMissingAttributeTypeTest", "[LoadSaveTest][tiny]")
{
  // No name and no type.
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute" << endl;
  f << "@data" << endl;
  f << "1" << endl;
  f.close();

  arma::mat dataset;
  DatasetInfo info;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info, true, true));

  // When fatal is false, LoadARFF() should fail without throwing.
  DatasetInfo info2;
  REQUIRE(LoadARFF("test.arff", dataset, info2, false, true) == false);

  // A name but no type.
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute a numeric" << endl;
  f << "@attribute b" << endl;
  f << "@data" << endl;
  f << "1, 2" << endl;
  f.close();

  DatasetInfo info3;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info3, true, true));

  remove("test.arff");
}

/**
 * A test to check whether the arff loader is case insensitive to declarations:
 * @relation, @attribute, @data.
 */
TEST_CASE("CaseTest", "[LoadSaveTest][tiny]")
{
  arma::mat dataset;

  DatasetMapper<IncrementPolicy> info;

  LoadARFF<double, IncrementPolicy>("casecheck.arff", dataset, info, true,
      true);

  REQUIRE(dataset.n_rows == 2);
  REQUIRE(dataset.n_cols == 3);
}

/**
 * Ensure that a failure happens if we set a category to use capital letters but
 * it receives them in lowercase.
 */
TEST_CASE("CategoryCaseTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation    \t test" << endl;
  f << endl;
  f << endl;
  f << "@attribute @@@@flfl {A, B, C, D}" << endl;
  f << endl;
  f << "% comment" << endl;
  f << "@attribute \"hello world\" string" << endl;
  f << "@attribute 12345 integer" << endl;
  f << "@attribute real real" << endl;
  f << "@attribute \"blah blah blah     \t \" numeric % comment" << endl;
  f << "% comment" << endl;
  f << "@data" << endl;
  f << "A, one, 3, 4.5, 6" << endl;
  f << "B, two, 4, 5.5, 7 % comment" << endl;
  f << "c, \"three five, six\", 5, 6.5, 8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = false;
  opts.Fatal() = true;

  // Make sure to parse with fatal errors (that's what the `true` parameter
  // means).
  REQUIRE_THROWS_AS(Load("test.arff", dataset, opts),
      std::runtime_error);

  remove("test.arff");
}

/**
 * A categorical attribute with an empty set of categories should be rejected.
 */
TEST_CASE("ARFFEmptyCategoriesTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute a numeric" << endl;
  f << "@attribute b {}" << endl;
  f << "@data" << endl;
  f << "1, x" << endl;
  f.close();

  arma::mat dataset;
  DatasetInfo info;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info, true, true));

  // When fatal is false, LoadARFF() should fail without throwing.
  DatasetInfo info2;
  REQUIRE(LoadARFF("test.arff", dataset, info2, false, true) == false);

  // Whitespace inside the braces is still an empty set.
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute b { }" << endl;
  f << "@data" << endl;
  f << "x" << endl;
  f.close();

  DatasetInfo info3;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info3, true, true));

  remove("test.arff");
}

/**
 * Blank lines and comment lines in the @data section do not contain data
 * points, and so they should be ignored by the ARFF loader.
 */
TEST_CASE("ARFFBlankLinesAndCommentsTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out | fstream::binary);
  f << "@relation test\n";
  f << "@attribute a numeric\n";
  f << "@attribute b numeric\n";
  f << "@data\n";
  f << "% a comment before any data\n";
  f << "\n";
  f << "1, 2\n";
  f << "   \n";
  f << "% a comment in the middle of the data\n";
  f << "3, 4\n";
  f << "\n";
  f << "5, 6\n";
  f << "% a trailing comment\n";
  f.close();

  arma::mat dataset;
  TextOptions opts;

  REQUIRE(Load("test.arff", dataset, opts) == true);
  REQUIRE(dataset.n_rows == 2);
  REQUIRE(dataset.n_cols == 3);

  // By default, data is transposed, so each column is a point.
  REQUIRE(dataset(0, 0) == Approx(1.0));
  REQUIRE(dataset(1, 0) == Approx(2.0));
  REQUIRE(dataset(0, 1) == Approx(3.0));
  REQUIRE(dataset(1, 1) == Approx(4.0));
  REQUIRE(dataset(0, 2) == Approx(5.0));
  REQUIRE(dataset(1, 2) == Approx(6.0));

  remove("test.arff");
}

/**
 * Ensure that ARFF files with or without a trailing newline can be loaded correctly.
 */
TEST_CASE("ARFFTrailingNewlineTest", "[LoadSaveTest][tiny]")
{
  for (const bool trailingNewline : { true, false })
  {
    fstream f;
    f.open("test.arff", fstream::out | fstream::binary);
    f << "@relation test\n";
    f << "@attribute a numeric\n";
    f << "@attribute b numeric\n";
    f << "@data\n";
    f << "1, 2\n";
    f << "3, 4\n";
    f << "5, 6";
    if (trailingNewline)
      f << "\n";
    f.close();

    arma::mat dataset;
    TextOptions opts;

    REQUIRE(Load("test.arff", dataset, opts) == true);
    REQUIRE(dataset.n_rows == 2);
    REQUIRE(dataset.n_cols == 3);

    remove("test.arff");
  }
}

/**
 * An @attribute declaration with a type that mlpack does not support should be
 * rejected.  Previously, such an attribute was silently skipped, which shifted
 * the types of all the attributes that followed it.
 */
TEST_CASE("ARFFUnsupportedAttributeTypeTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute when date" << endl;
  f << "@attribute a numeric" << endl;
  f << "@data" << endl;
  f << "2020-01-01, 1" << endl;
  f.close();

  arma::mat dataset;
  DatasetInfo info;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info, true, true));

  // When fatal is false, LoadARFF() should fail without throwing.
  DatasetInfo info2;
  REQUIRE(LoadARFF("test.arff", dataset, info2, false, true) == false);

  // An empty attribute type is also not supported.
  f.open("test.arff", fstream::out);
  f << "@relation test" << endl;
  f << "@attribute a \"\"" << endl;
  f << "@data" << endl;
  f << "1" << endl;
  f.close();

  DatasetInfo info3;
  REQUIRE_THROWS(LoadARFF("test.arff", dataset, info3, true, true));

  remove("test.arff");
}

/**
 * Inline comments must not consume a percent-prefixed nominal value.
 */
TEST_CASE("ARFFCommentAfterNominalTypeTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("nominal_comment.arff", fstream::out);
  f << "@relation nominal" << endl;
  f << "@attribute first numeric % units" << endl;
  f << "@attribute level {low, %high} % nominal label" << endl;
  f << "@attribute last real" << endl;
  f << "@data" << endl;
  f << "1,%high,2" << endl;
  f << "3,low,4" << endl;
  f.close();

  arma::mat dataset;
  DatasetInfo info;
  const bool loaded = LoadARFF("nominal_comment.arff", dataset, info,
      false, true);
  remove("nominal_comment.arff");
  REQUIRE(loaded);
  REQUIRE(dataset.n_rows == 3);
  REQUIRE(dataset.n_cols == 2);
  REQUIRE(dataset(0, 0) == 1.0);
  REQUIRE(dataset(2, 1) == 4.0);
  REQUIRE(info.UnmapString(size_t(dataset(1, 0)), 1, 0) == "%high");
  REQUIRE(info.UnmapString(size_t(dataset(1, 1)), 1, 0) == "low");
}

/**
 * Test that a CSV with the wrong number of columns fails.
 */
TEST_CASE("MalformedCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 2, 3, 4" << endl;
  f << "5, 6, 7" << endl;
  f << "8, 9, 10, 11" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  REQUIRE(!Load("test.csv", dataset, opts));

  remove("test.csv");
}

/**
 * Test that a TSV can load with LoadCSV.
 */
TEST_CASE("LoadCSVTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.tsv", fstream::out);
  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  REQUIRE(Load("test.tsv", dataset, opts));

  REQUIRE(dataset.n_cols == 2);
  REQUIRE(dataset.n_rows == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(dataset[i] == i + 1);

  remove("test.tsv");
}

/**
 * Test that a text file can load with LoadCSV.
 */
TEST_CASE("LoadCSVTXTTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.txt", fstream::out);
  f << "1 2 3 4" << endl;
  f << "5 6 7 8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts = Categorical;

  REQUIRE(Load("test.txt", dataset, opts));

  REQUIRE(dataset.n_cols == 2);
  REQUIRE(dataset.n_rows == 4);

  for (size_t i = 0; i < 8; ++i)
    REQUIRE(dataset[i] == i + 1);

  remove("test.txt");
}

/**
 * Test that a non-transposed CSV with the wrong number of columns fails.
 */
TEST_CASE("MalformedNoTransposeCSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, 2, 3, 4" << endl;
  f << "5, 6, 7" << endl;
  f << "8, 9, 10, 11" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  REQUIRE(!Load("test.csv", dataset, opts));

  remove("test.csv");
}

/**
 * Test that a non-transposed TSV can load with LoadCSV.
 */
TEST_CASE("LoadCSVNoTransposeTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.tsv", fstream::out);
  f << "1\t2\t3\t4" << endl;
  f << "5\t6\t7\t8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  REQUIRE(Load("test.tsv", dataset, opts));

  REQUIRE(dataset.n_cols == 4);
  REQUIRE(dataset.n_rows == 2);

  REQUIRE(dataset[0] == 1);
  REQUIRE(dataset[1] == 5);
  REQUIRE(dataset[2] == 2);
  REQUIRE(dataset[3] == 6);
  REQUIRE(dataset[4] == 3);
  REQUIRE(dataset[5] == 7);
  REQUIRE(dataset[6] == 4);
  REQUIRE(dataset[7] == 8);

  remove("test.tsv");
}

/**
 * Test that a non-transposed text file can load with LoadCSV.
 */
TEST_CASE("LoadCSVNoTransposeTXTTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.txt", fstream::out);
  f << "1 2 3 4" << endl;
  f << "5 6 7 8" << endl;
  f.close();

  arma::mat dataset;
  TextOptions opts;
  opts.Categorical() = true;
  opts.NoTranspose() = true;
  opts.Fatal() = false;

  REQUIRE(Load("test.txt", dataset, opts));

  REQUIRE(dataset.n_cols == 4);
  REQUIRE(dataset.n_rows == 2);

  REQUIRE(dataset[0] == 1);
  REQUIRE(dataset[1] == 5);
  REQUIRE(dataset[2] == 2);
  REQUIRE(dataset[3] == 6);
  REQUIRE(dataset[4] == 3);
  REQUIRE(dataset[5] == 7);
  REQUIRE(dataset[6] == 4);
  REQUIRE(dataset[7] == 8);

  remove("test.txt");
}

/**
 * Make sure if we load a CSV with a header, that that header doesn't get loaded
 * as a point.
 */
TEST_CASE("LoadCSVHeaderTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a,b,c,d" << endl;
  f << "1,2,3,4" << endl;
  f << "5,6,7,8" << endl;

  arma::mat dataset;
  TextOptions opts;
  opts.HasHeaders() = true;
  Load("test.csv", dataset, opts);

  arma::field<std::string> headers = opts.Headers();

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 2);
  REQUIRE(headers.n_elem == 4);
  REQUIRE(headers.at(0) == "a");
  REQUIRE(headers.at(1) == "b");
  REQUIRE(headers.at(2) == "c");
  REQUIRE(headers.at(3) == "d");
}

TEST_CASE("DataOptionsTest", "[LoadSaveTest][tiny]")
{
  DataOptions opts1, opts2, opts3;

  opts1.Fatal() = false;
  opts2.Fatal() = false;
  opts1.Format() = FileType::FileTypeUnknown;
  opts2.Format() = FileType::CSVASCII;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.Format() == FileType::CSVASCII);

  opts1.Fatal() = true;
  opts2.Fatal() = true;
  opts1.Format() = FileType::AutoDetect;
  opts2.Format() = FileType::RawASCII;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.Format() == FileType::RawASCII);

  opts2.Fatal() = true;
  opts1.Format() = FileType::RawASCII;
  opts2.Format() = FileType::AutoDetect;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.Format() == FileType::RawASCII);

  opts1.Format() = FileType::CSVASCII;
  opts2.Format() = FileType::FileTypeUnknown;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Format() == FileType::CSVASCII);
}

TEST_CASE("MatrixOptionsTest", "[LoadSaveTest][tiny]")
{
  MatrixOptions opts1, opts2, opts3;

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts2.Fatal() = false;
  opts2.NoTranspose() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts2.Fatal() = true;
  opts2.NoTranspose() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);

  opts1.Fatal() = true;
  opts2.Fatal() = false;
  opts1.NoTranspose() = true;
  opts2.NoTranspose() = false;
  REQUIRE_THROWS_AS(opts3 = opts1 + opts2, std::invalid_argument);

  opts1.Fatal() = false;
  opts2.Fatal() = true;
  opts1.NoTranspose() = false;
  opts2.NoTranspose() = true;
  REQUIRE_THROWS_AS(opts3 = opts1 + opts2, std::invalid_argument);
}

TEST_CASE("TextOptionsTest", "[LoadSaveTest][tiny]")
{
  TextOptions opts1, opts2, opts3;

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  opts2.Fatal() = false;
  opts2.NoTranspose() = false;
  opts2.Categorical() = false;
  opts2.HasHeaders() = false;
  opts2.MissingToNan() = false;
  opts2.Semicolon() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts2.Fatal() = true;
  opts2.NoTranspose() = true;
  opts2.Categorical() = true;
  opts2.HasHeaders() = true;
  opts2.MissingToNan() = true;
  opts2.Semicolon() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts2.Fatal() = false;
  opts2.NoTranspose() = false;
  opts2.Categorical() = false;
  opts2.HasHeaders() = false;
  opts2.MissingToNan() = false;
  opts2.Semicolon() = false;

  REQUIRE_THROWS_AS(opts3 = opts1 + opts2, std::invalid_argument);
}

TEST_CASE("MatrixDataOptionsTest", "[LoadSaveTest][tiny]")
{
  MatrixOptions opts1;
  DataOptions opts2;

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  auto opts3 = opts1 + opts2;
  static_assert(std::is_same_v<decltype(opts3), MatrixOptions>);
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts2.Fatal() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts2.Fatal() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);

  opts1.Fatal() = true;
  opts2.Fatal() = false;
  REQUIRE_THROWS_AS(opts3 = opts1 + opts2, std::invalid_argument);

  opts1.Fatal() = false;
  opts2.Fatal() = true;
  REQUIRE_THROWS_AS(opts3 = opts1 + opts2, std::invalid_argument);
}

TEST_CASE("TextDataOptionsTest", "[LoadSaveTest][tiny]")
{
  TextOptions opts1;
  DataOptions opts2;

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  auto opts3 = opts1 + opts2;
  static_assert(std::is_same_v<decltype(opts3), TextOptions>);
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  opts2.Fatal() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts2.Fatal() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
}

TEST_CASE("MatrixTextOptionsTest", "[LoadSaveTest][tiny]")
{
  TextOptions opts1;
  MatrixOptions opts2;

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  auto opts3 = opts1 + opts2;
  static_assert(std::is_same_v<decltype(opts3), TextOptions>);
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);

  opts1.Fatal() = false;
  opts1.NoTranspose() = false;
  opts1.Categorical() = false;
  opts1.HasHeaders() = false;
  opts1.MissingToNan() = false;
  opts1.Semicolon() = false;
  opts2.NoTranspose() = false;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == false);
  REQUIRE(opts3.NoTranspose() == false);
  REQUIRE(opts3.Categorical() == false);
  REQUIRE(opts3.HasHeaders() == false);
  REQUIRE(opts3.MissingToNan() == false);
  REQUIRE(opts3.Semicolon() == false);

  opts1.Fatal() = true;
  opts1.NoTranspose() = true;
  opts1.Categorical() = true;
  opts1.HasHeaders() = true;
  opts1.MissingToNan() = true;
  opts1.Semicolon() = true;
  opts2.NoTranspose() = true;
  opts3 = opts1 + opts2;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
  opts3 = opts2 + opts1;
  REQUIRE(opts3.Fatal() == true);
  REQUIRE(opts3.NoTranspose() == true);
  REQUIRE(opts3.Categorical() == true);
  REQUIRE(opts3.HasHeaders() == true);
  REQUIRE(opts3.MissingToNan() == true);
  REQUIRE(opts3.Semicolon() == true);
}

// These tests only work with Armadillo 12, as we need the `strict` option to be
// available in Armadillo.
#if ARMA_VERSION_MAJOR >= 12

TEST_CASE("LoadCSVNoHeaderTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a,b,c,d" << endl;
  f << "1,2,3,4" << endl;
  f << "5,6,7,8" << endl;

  arma::mat dataset;
  TextOptions opts;
  opts.HasHeaders() = false;
  opts.MissingToNan() = true;
  REQUIRE(Load("test.csv", dataset, opts) == true);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);
  REQUIRE(std::isnan(dataset.at(0, 0)) == true);
  REQUIRE(std::isnan(dataset.at(1, 0)) == true);
  REQUIRE(std::isnan(dataset.at(2, 0)) == true);
  REQUIRE(std::isnan(dataset.at(3, 0)) == true);
}

#endif

TEST_CASE("LoadVectorCSVFiles", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0.csv", "f1.csv", "f2.csv", "f3.csv",
      "f4.csv", "f5.csv", "f6.csv", "f7.csv", "f8.csv", "f9.csv"};

  arma::mat dataset;
  TextOptions opts;
  REQUIRE(Load(files, dataset, opts) == true);

  REQUIRE(dataset.n_rows == 5);
  REQUIRE(dataset.n_cols == 100);
  REQUIRE(dataset(0, 10) == 1.0);
}

TEST_CASE("LoadVectorCSVOneFile", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0.csv"};

  arma::mat dataset;
  TextOptions opts;
  REQUIRE(Load(files, dataset, opts) == true);

  REQUIRE(dataset.n_rows == 5);
  REQUIRE(dataset.n_cols == 10);
}

TEST_CASE("LoadVectorCSVEmptyFile", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = false;
  REQUIRE(Load(files, dataset, opts) == false);
}

TEST_CASE("LoadVectorCSVDiffCols", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0.csv", "f10.csv"};

  arma::mat dataset;
  TextOptions opts;
  REQUIRE(Load(files, dataset, opts) == false);
}

TEST_CASE("LoadVectorCSVDiffHeaders", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0header.csv", "f10header.csv"};

  arma::mat dataset;
  TextOptions opts;
  opts.HasHeaders() = true;
  REQUIRE(Load(files, dataset, opts) == false);
}

// These tests only work with Armadillo 12, as we need the `strict` option to be
// available in Armadillo.
#if ARMA_VERSION_MAJOR >= 12

TEST_CASE("LoadVectorCSVDiffNoHeaders", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0header.csv", "f10header.csv"};

  arma::mat dataset;
  TextOptions opts;
  opts.HasHeaders() = false;
  opts.MissingToNan() = true;
  REQUIRE(Load(files, dataset, opts) == true);

  REQUIRE(dataset.n_rows == 5);
  REQUIRE(dataset.n_cols == 22);
  REQUIRE(std::isnan(dataset.at(0, 0)) == true);
  REQUIRE(std::isnan(dataset.at(1, 0)) == true);
  REQUIRE(std::isnan(dataset.at(2, 0)) == true);
  REQUIRE(std::isnan(dataset.at(3, 0)) == true);
  // Check the Nan from the second file
  REQUIRE(std::isnan(dataset.at(0, 11)) == true);
  REQUIRE(std::isnan(dataset.at(1, 11)) == true);
  REQUIRE(std::isnan(dataset.at(2, 11)) == true);
  REQUIRE(std::isnan(dataset.at(3, 11)) == true);
}

#endif

TEST_CASE("LoadVectorCSVFilesNoTranspose", "[LoadSaveTest][tiny]")
{
  std::vector<std::string> files = {"f0.csv", "f1.csv", "f2.csv", "f3.csv",
      "f4.csv", "f5.csv", "f6.csv", "f7.csv", "f8.csv", "f9.csv"};

  arma::mat dataset;
  TextOptions opts;
  opts.NoTranspose() = true;
  opts.Fatal() = true;
  REQUIRE(Load(files, dataset, opts) == true);

  REQUIRE(dataset.n_rows == 100);
  REQUIRE(dataset.n_cols == 5);
}

// These tests only work with Armadillo 12, as we need the `strict` option to be
// available in Armadillo.
#if ARMA_VERSION_MAJOR >= 12

TEST_CASE("LoadCSVMissingNanTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, , 3, 4" << std::endl;
  f << "5, 6, 7, 8" << std::endl;
  f << "9, 10, 11, 12" << std::endl;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = false;
  opts.NoTranspose() = true;
  opts.MissingToNan() = true;

  Load("test.csv", dataset, opts);

  REQUIRE(dataset.n_rows == 3);
  REQUIRE(dataset.n_cols == 4);
  REQUIRE(std::isnan(dataset.at(0, 1)) == true);

  remove("test.csv");
}

TEST_CASE("LoadCSVMissingNanTestTransposed", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, , 3, 4" << std::endl;
  f << "5, 6, 7, 8" << std::endl;
  f << "9, 10, 11, 12" << std::endl;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = false;
  opts.NoTranspose() = false;
  opts.MissingToNan() = true;

  Load("test.csv", dataset, opts);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);
  REQUIRE(std::isnan(dataset.at(1, 0)) == true);

  remove("test.csv");
}

TEST_CASE("LoadCSVMissingNanTestTransposedInOptions", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1, , 3, 4" << std::endl;
  f << "5, 6, 7, 8" << std::endl;
  f << "9, 10, 11, 12" << std::endl;

  arma::mat dataset;

  Load("test.csv", dataset, MissingToNan);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);
  REQUIRE(std::isnan(dataset.at(1, 0)) == true);

  remove("test.csv");
}

#endif

TEST_CASE("LoadCSVSemicolon", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1; 2; 3; 4" << std::endl;
  f << "5; 6; 7; 8" << std::endl;
  f << "9; 10; 11; 12" << std::endl;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = false;
  opts.NoTranspose() = false;
  opts.Semicolon() = true;

  Load("test.csv", dataset, opts);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);

  remove("test.csv");
}

TEST_CASE("LoadCSVSemicolonInOptions", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "1; 2; 3; 4" << std::endl;
  f << "5; 6; 7; 8" << std::endl;
  f << "9; 10; 11; 12" << std::endl;

  arma::mat dataset;

  Load("test.csv", dataset, Semicolon);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);

  remove("test.csv");
}

TEST_CASE("LoadCSVSemicolonHeader", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a;b;c;d" << std::endl;
  f << "1;2;3;4" << std::endl;
  f << "5;6;7;8" << std::endl;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = true;
  opts.NoTranspose() = false;
  opts.Semicolon() = true;
  opts.HasHeaders() = true;

  Load("test.csv", dataset, opts);

  arma::field<std::string> headers = opts.Headers();

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 2);
  REQUIRE(headers.at(0) == "a");
  REQUIRE(headers.at(1) == "b");
  REQUIRE(headers.at(2) == "c");
  REQUIRE(headers.at(3) == "d");

  remove("test.csv");
}

#if ARMA_VERSION_MAJOR >= 12

TEST_CASE("LoadCSVSemicolonMissingToNanHeader", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a;b;c;d" << std::endl;
  f << ";;3;4" << std::endl;
  f << "5;6;7;8" << std::endl;

  arma::mat dataset;
  TextOptions opts;
  opts.Fatal() = false;
  opts.NoTranspose() = true;
  opts.Semicolon() = true;
  opts.HasHeaders() = true;
  opts.MissingToNan() = true;

  Load("test.csv", dataset, opts);

  arma::field<std::string> headers = opts.Headers();

  REQUIRE(dataset.n_rows == 2);
  REQUIRE(dataset.n_cols == 4);
  REQUIRE(headers.at(0) == "a");
  REQUIRE(headers.at(1) == "b");
  REQUIRE(headers.at(2) == "c");
  REQUIRE(headers.at(3) == "d");
  REQUIRE(std::isnan(dataset.at(0, 0)) == true);
  REQUIRE(std::isnan(dataset.at(0, 1)) == true);
  remove("test.csv");
}

TEST_CASE("LoadCSVSemicolonMissingToNanHeaderInOptions", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.csv", fstream::out);
  f << "a;b;c;d" << std::endl;
  f << ";;3;4" << std::endl;
  f << "5;6;7;8" << std::endl;

  arma::mat dataset;

  Load("test.csv", dataset,
      NoFatal + NoTranspose + Semicolon + HasHeaders + MissingToNan);

  REQUIRE(dataset.n_rows == 2);
  REQUIRE(dataset.n_cols == 4);
  REQUIRE(std::isnan(dataset.at(0, 0)) == true);
  REQUIRE(std::isnan(dataset.at(0, 1)) == true);
  remove("test.csv");
}

#ifndef MLPACK_DISABLE_HTTPLIB

TEST_CASE("URLTests", "[LoadSaveTest]")
{
  std::string host, filename, testUrl;
  int port;

  // 1.  Simple file
  testUrl = "https://example.com/files/report.pdf";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "report.pdf");

  // 2.  Image file
  testUrl = "http://cdn.server.org/images/photo.jpg";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "cdn.server.org");
  REQUIRE(filename == "photo.jpg");

  // 3.  With port + file"
  testUrl = "https://example.com:8080/api/data/export.csv";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "export.csv");
  REQUIRE(port == 8080);

  // 4.  Compound extension
  testUrl = "ftp://files.host.net:21/backup/archive.tar.gz";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 5.  File + query
  testUrl = "https://example.com/docs/manual.html?page=3";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "manual.html");

  // 6.  File + fragment
  testUrl = "https://example.com/docs/manual.html#chapter2";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "manual.html");

  // 7.  File + query + fragment// ---- No filename / path-only ----
  testUrl = "https://example.com/dl/setup.exe?v=2.1&os=win#mirror";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "setup.exe");

  // Our target here is to show that we are not modifying the filename.
  filename = "";
  // 8.  Basic URL
  testUrl = "https://example.com";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "");

  // 9.  Trailing slash only
  testUrl = "https://example.com/";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "");

  // 10. Path with no extension// ---- Deep paths ----
  testUrl = "https://example.com/api/v2/users";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "users");

  // 11. Deeply nested file
  testUrl = "https://cdn.example.com/a/b/c/d/e/f/deep_file.wasm";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "cdn.example.com");
  REQUIRE(filename == "deep_file.wasm");

  // 12. Trailing slash (no file)// ---- Special filenames ----
  filename = "";
  testUrl = "https://example.com/path/to/dir/";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "");

  // 13. Dotfile (no extension)
  filename = "";
  testUrl = "https://example.com/.hidden";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == ".hidden");

  // 14. Dotfile with extension
  filename = "";
  testUrl = "https://example.com/files/.env.production";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == ".env.production");

  // 15. URL-encoded spaces + parens
  filename = "";
  testUrl = "https://example.com/files/my%20file%20(1).pdf";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "my%20file%20(1).pdf");

  // 16. Unicode in filename// ---- Edge cases ----
  filename = "";
  testUrl = "https://example.com/files/résumé.docx";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "résumé.docx");

  // 17. IP address as host
  filename = "";
  testUrl = "https://192.168.1.1:3000/logs/debug.log";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "192.168.1.1");
  REQUIRE(filename == "debug.log");
  REQUIRE(port == 3000);

  // 18. Port, no path, no file
  filename = "";
  testUrl = "https://example.com:443";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "");
  REQUIRE(port == 443);

  // 19. Localhost
  filename = "";
  testUrl = "http://localhost:8080/index.html";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "localhost");
  REQUIRE(filename == "index.html");
  REQUIRE(port == 8080);

  // 20. Many dots in filename
  filename = "";
  testUrl = "https://example.com/file.backup.2024.01.15.sql.gz";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "example.com");
  REQUIRE(filename == "file.backup.2024.01.15.sql.gz");

  // 21 Corrupt URL
  testUrl = "https://";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 22 No URL
  testUrl = "";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 23 Invalid host with special chars
  testUrl = "https://!@#$%^*^&*.com/invalid";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 24 Invalid host with trailing dots
  testUrl = "https://examplesofinvalid..com/invalid";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 25 invalid host with capital letter
  testUrl = "https://examplesofinvalid..com/invalid";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 26 Invalid host with capital letter
  testUrl = "https://examplesofinvalid..com/invalid";
  REQUIRE_THROWS_AS(ParseURL(testUrl, host, filename, port),
      std::runtime_error);

  // 27. Double ltd at the end + port number
  port = -1;
  testUrl = "http://localhost.co.uk:8080/index.html";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "localhost.co.uk");
  REQUIRE(filename == "index.html");
  REQUIRE(port == 8080);

  // 28. 3 number port number + https + a filename
  port = -1;
  testUrl = "https://localhost:330/index.html";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "localhost");
  REQUIRE(filename == "index.html");
  REQUIRE(port == 330);

  port = -1;
  testUrl = "http://www.mlpack.org/file_with_no_extension";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "www.mlpack.org");
  REQUIRE(filename == "file_with_no_extension");

  filename = "something_random";
  testUrl = "http://www.mlpack.org/";
  ParseURL(testUrl, host, filename, port);
  REQUIRE(host == "www.mlpack.org");
  REQUIRE(filename == "");
}

TEST_CASE("DownLoadFileOnlyAndLoad", "[LoadSaveTest]")
{
  arma::mat dataset;
  REQUIRE(Load("https://datasets.mlpack.org/iris_centroids.csv",
        dataset, Fatal + Transpose) == true);
}

TEST_CASE("DownLoadFileOnlyAndLoadCategorical", "[LoadSaveTest]")
{
  arma::mat dataset;
  TextOptions opts = Fatal + Categorical;
  REQUIRE(Load("https://datasets.mlpack.org/iris.arff",
        dataset, opts) == true);
}

TEST_CASE("DownLoad404File", "[LoadSaveTest]")
{
  arma::mat dataset;
  REQUIRE_THROWS_AS(Load("http://datasets.mlpack.org/nonexistent_file.csv",
        dataset, Fatal + Transpose), std::runtime_error);
}

#endif

#endif

/**
 * Test that the TSV format loads correctly.
 */
TEST_CASE("LoadTSVTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.tsv", fstream::out);
  f << "1\t2\t3\t4" << std::endl;
  f << "5\t6\t7\t8" << std::endl;
  f << "9\t10\t11\t12" << std::endl;

  arma::mat dataset;

  Load("test.tsv", dataset, TSV);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);
  for (size_t i = 0; i < dataset.n_elem; ++i)
    REQUIRE(dataset[i] == Approx(i + 1));

  remove("test.tsv");
}

/**
 * Test that the TSV format loads correctly for categorical data.
 */
TEST_CASE("LoadTSVCategoricalTest", "[LoadSaveTest][tiny]")
{
  fstream f;
  f.open("test.tsv", fstream::out);
  f << "1\t2\ta\t4" << std::endl;
  f << "5\t6\tb\t8" << std::endl;
  f << "9\t10\tc\t12" << std::endl;

  arma::mat dataset;

  TextOptions opts = TSV + Fatal + Categorical;
  Load("test.tsv", dataset, opts);

  REQUIRE(dataset.n_rows == 4);
  REQUIRE(dataset.n_cols == 3);
  REQUIRE(dataset[0] == Approx(1));
  REQUIRE(dataset[1] == Approx(2));
  REQUIRE(dataset[2] == Approx(0));
  REQUIRE(dataset[3] == Approx(4));

  remove("test.tsv");
}

/*
 * Ensure that saving with HasHeaders() produces a file that has headers.
 */
TEST_CASE("SaveCSVWithHeaders", "[LoadSaveTest][tiny]")
{
  arma::mat X = arma::randi<arma::mat>(3, 20, arma::distr_param(0, 100));
  TextOptions opts;
  opts.HasHeaders() = true;
  opts.Headers() = { "a", "b", "c" };
  Save("test.csv", X, opts);

  arma::mat Y;
  TextOptions opts2;
  opts2.HasHeaders() = true;
  Load("test.csv", Y, opts2);

  REQUIRE(opts2.Headers().size() == 3);
  REQUIRE(opts2.Headers()[0] == "a");
  REQUIRE(opts2.Headers()[1] == "b");
  REQUIRE(opts2.Headers()[2] == "c");
  REQUIRE(arma::approx_equal(X, Y, "both", 1e-5, 1e-5));

  remove("test.csv");
}

#ifndef MLPACK_DISABLE_DR_LIBS

//
// The audio files below are published under the CC-0 license.
// https://github.com/pdx-cs-sound/wavs
// MP3 versions generated manually from the original wav using ffmpeg.
//
TEST_CASE("LoadWAVFileNoOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE(Load("voice.wav", matrix) == true);
}

TEST_CASE("LoadWAVFileSubOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE(Load("voice.wav", matrix, WAV + Fatal) == true);
}

TEST_CASE("LoadWAVFileSubOptionsSparse", "[LoadSaveTest]")
{
  arma::sp_mat matrix;
  REQUIRE(Load("voice.wav", matrix, WAV + Fatal) == true);
}

TEST_CASE("LoadWAVNoFile", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE_THROWS_AS(Load("nofile.wav", matrix, WAV + Fatal),
      std::runtime_error);
}

TEST_CASE("LoadWAVFileOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + WAV;
  REQUIRE(Load("voice.wav", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 237568);
  REQUIRE(opts.AudioDuration() == 4);
  REQUIRE(opts.BitsPerSample() == 16);
  REQUIRE(opts.Channels() == 1);
  REQUIRE(opts.SampleRate() == 48000);
}

TEMPLATE_TEST_CASE("LoadWAVFileOptionsTypes", "[LoadSaveTest]", uint8_t,
    uint16_t, uint32_t, uint64_t, int8_t, int16_t, int32_t, int64_t)
{
  typedef TestType eT;

  arma::Mat<eT>  mat,  matMP3, mat2;

  AudioOptions optsWAV = Fatal + WAV;
  AudioOptions optsMP3 = Fatal + MP3;

  REQUIRE(Load("voice.wav", mat,  optsWAV) == true);

  REQUIRE(Load("voice.mp3", matMP3,  optsMP3) == true);

  REQUIRE(mat.n_cols == 1);
  REQUIRE(mat.n_rows == 237568);

  // MP3
  REQUIRE(matMP3.n_cols == 1);
  REQUIRE(matMP3.n_rows == 237568);

  REQUIRE(Save("voice2.wav", mat,  optsWAV) == true);

  REQUIRE(Load("voice2.wav", mat2,  optsWAV) == true);

  REQUIRE(mat.n_cols == 1);
  REQUIRE(mat.n_rows == 237568);

  remove("voice2.wav");
}

TEST_CASE("LoadWAVFileOptionsStereo", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + WAV;
  REQUIRE(Load("collectathon_1_sec.wav", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 88200);
  REQUIRE(opts.AudioDuration() == 1);
  REQUIRE(opts.BitsPerSample() == 16);
  REQUIRE(opts.Channels() == 2);
  REQUIRE(opts.SampleRate() == 44100);
}

TEST_CASE("SaveWAVFileOptions", "[LoadSaveTest]")
{
  arma::mat matrix, matrix2;
  AudioOptions opts = Fatal + WAV;
  REQUIRE(Load("voice.wav", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 237568);
  REQUIRE(opts.AudioDuration() == 4);
  REQUIRE(opts.BitsPerSample() == 16);
  REQUIRE(opts.Channels() == 1);
  REQUIRE(opts.SampleRate() == 48000);

  REQUIRE(Save("voice2.wav", matrix, opts) == true);

  AudioOptions opts2 = Fatal + WAV;
  REQUIRE(Load("voice2.wav", matrix2, opts2) == true);
  REQUIRE(matrix.n_rows == matrix2.n_rows);
  REQUIRE(matrix.n_cols == matrix2.n_cols);
  REQUIRE(opts2.AudioDuration() == opts.AudioDuration());
  REQUIRE(opts2.BitsPerSample() == opts.BitsPerSample());
  REQUIRE(opts2.Channels() == opts.Channels());
  REQUIRE(opts2.SampleRate() == opts.SampleRate());
}

TEST_CASE("SaveWAVFileOptionsPCM32", "[LoadSaveTest]")
{
  arma::mat matrix, matrix2;
  AudioOptions opts = Fatal + WAV;
  REQUIRE(Load("voice.wav", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 237568);
  REQUIRE(opts.AudioDuration() == 4);
  REQUIRE(opts.BitsPerSample() == 16);
  REQUIRE(opts.Channels() == 1);
  REQUIRE(opts.SampleRate() == 48000);

  // Force saving the file as 32 bit
  opts.BitsPerSample() = 32;
  REQUIRE(Save("voice2.wav", matrix, opts) == true);

  AudioOptions opts2 = Fatal + WAV;
  REQUIRE(Load("voice2.wav", matrix2, opts2) == true);
  REQUIRE(matrix.n_rows == matrix2.n_rows);
  REQUIRE(matrix.n_cols == matrix2.n_cols);
  REQUIRE(opts2.AudioDuration() == opts.AudioDuration());
  REQUIRE(opts2.BitsPerSample() == 32);
  REQUIRE(opts2.Channels() == opts.Channels());
  REQUIRE(opts2.SampleRate() == opts.SampleRate());

  remove("voice2.wav");
}

TEST_CASE("SaveWAVFileNoOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + WAV;
  REQUIRE_THROWS_AS(Save("voice2.wav", matrix, opts), std::runtime_error);
}

TEST_CASE("LoadMP3FileNoOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE(Load("voice.mp3", matrix) == true);
}

TEST_CASE("LoadMP3FileSubOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE(Load("voice.mp3", matrix, MP3 + Fatal) == true);
}

TEST_CASE("LoadMP3FileSubOptionsSparse", "[LoadSaveTest]")
{
  arma::sp_mat matrix;
  REQUIRE(Load("voice.mp3", matrix, MP3 + Fatal) == true);
}

TEST_CASE("LoadMP3NoFile", "[LoadSaveTest]")
{
  arma::mat matrix;
  REQUIRE_THROWS_AS(Load("nofile.mp3", matrix, MP3 + Fatal),
      std::runtime_error);
}

TEST_CASE("LoadMP3FileOptions", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + MP3;
  REQUIRE(Load("voice.mp3", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 237568);
  REQUIRE(opts.AudioDuration() == 4);
  REQUIRE(opts.BitsPerSample() == 64);
  REQUIRE(opts.Channels() == 1);
  REQUIRE(opts.SampleRate() == 48000);
}

TEST_CASE("LoadMP3FileOptionsStereoPCM16", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + MP3;
  REQUIRE(Load("collectathon_1_sec.mp3", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 88200);
  REQUIRE(opts.AudioDuration() == 1);
  REQUIRE(opts.BitsPerSample() == 64);
  REQUIRE(opts.Channels() == 2);
  REQUIRE(opts.SampleRate() == 44100);
}

TEST_CASE("LoadMP3FileOptionsStereo", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + MP3;
  REQUIRE(Load("collectathon_1_sec.mp3", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 88200);
  REQUIRE(opts.AudioDuration() == 1);
  REQUIRE(opts.BitsPerSample() == 64);
  REQUIRE(opts.Channels() == 2);
  REQUIRE(opts.SampleRate() == 44100);
}

TEST_CASE("LoadMP3SaveWAV", "[LoadSaveTest]")
{
  arma::mat matrix;
  AudioOptions opts = Fatal + MP3;
  REQUIRE(Load("collectathon_1_sec.mp3", matrix, opts) == true);
  REQUIRE(matrix.n_cols == 1);
  REQUIRE(matrix.n_rows == 88200);
  REQUIRE(opts.AudioDuration() == 1);
  REQUIRE(opts.BitsPerSample() == 64);
  REQUIRE(opts.Channels() == 2);
  REQUIRE(opts.SampleRate() == 44100);

  AudioOptions opts2 = Fatal + WAV;
  opts2.Channels() = opts.Channels();
  opts2.BitsPerSample() = opts.BitsPerSample();
  opts2.SampleRate() = opts.SampleRate();
  REQUIRE(Save("collectathon2_1_sec.wav", matrix, opts2) == true);

  remove("collectathon2_1_sec.wav");
}

TEMPLATE_TEST_CASE("SaveWavCheck", "[LoadSaveTest]", float, double, int16_t,
    int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t)
{
  typedef TestType eT;

  size_t sampleRate = 16000;
  double frequency = 440.0;

  arma::vec t = arma::linspace<arma::vec>(0, sampleRate - 1, sampleRate);
  arma::vec sineWave = arma::sin(2.0 * M_PI * frequency * t / sampleRate);

  arma::Mat<eT> signal(sampleRate, 1);

  if constexpr (std::is_floating_point_v<eT>)
  {
    signal = arma::conv_to<arma::Mat<eT>>::from(0.5 * sineWave);
  }
  else if constexpr (std::is_signed_v<eT>)
  {
    double halfMax = std::numeric_limits<eT>::max() * 0.5;
    signal = arma::conv_to<arma::Mat<eT>>::from(halfMax * sineWave);
  }
  else
  {
    double mid = std::numeric_limits<eT>::max() / 2.0;
    double quarter = mid / 2.0;
    signal = arma::conv_to<arma::Mat<eT>>::from(mid + quarter * sineWave);
  }

  AudioOptions saveOpts;
  saveOpts.Format() = FileType::WAV;
  saveOpts.Channels() = 1;
  saveOpts.SampleRate() = sampleRate;
  saveOpts.BitsPerSample() = 8 * sizeof(eT);
  REQUIRE(Save("test_range.wav", signal, saveOpts) == true);

  arma::Mat<eT> matrix;
  AudioOptions loadOpts = Fatal + WAV;
  REQUIRE(Load("test_range.wav", matrix, loadOpts) == true);
  REQUIRE(matrix.n_elem == sampleRate);

  if constexpr (std::is_floating_point_v<eT>)
  {
    eT minVal = matrix.min();
    eT maxVal = matrix.max();
    double meanVal = arma::as_scalar(arma::mean(
        arma::conv_to<arma::mat>::from(matrix)));

    REQUIRE(minVal >= -0.52);
    REQUIRE(maxVal <= 0.52);
    REQUIRE(maxVal >= 0.475);
    REQUIRE(minVal <= -0.475);
    REQUIRE(std::abs(meanVal) < 0.02);
  }
  else if constexpr (std::is_signed_v<eT>)
  {
    double typeMax = std::numeric_limits<eT>::max();
    double halfRange = typeMax * 0.5;

    double minVal = matrix.min();
    double maxVal = matrix.max();
    double meanVal = arma::as_scalar(arma::mean(
        arma::conv_to<arma::mat>::from(matrix)));

    REQUIRE(maxVal <= halfRange * 1.05);
    REQUIRE(minVal >= -halfRange * 1.05);
    REQUIRE(maxVal >= halfRange * 0.95);
    REQUIRE(minVal <= -halfRange * 0.95);
    REQUIRE(std::abs(meanVal) < typeMax * 0.02);
  }
  else
  {
    double typeMax = std::numeric_limits<eT>::max();
    double mid = typeMax / 2.0;
    double quarter = mid / 2.0;

    double minVal = matrix.min();
    double maxVal = matrix.max();
    double meanVal = arma::as_scalar(arma::mean(
        arma::conv_to<arma::mat>::from(matrix)));

    REQUIRE(minVal >= (mid - quarter) * 0.90);
    REQUIRE(maxVal <= (mid + quarter) * 1.10);
    REQUIRE(maxVal >= (mid + quarter * 0.95));
    REQUIRE(minVal <= (mid - quarter * 0.95));
    REQUIRE(std::abs(meanVal - mid) < typeMax * 0.02);
  }

  remove("test_range.wav");
}

TEMPLATE_TEST_CASE("SaveWavCheck8bps", "[LoadSaveTest]",
    (std::tuple<float, float>),
    (std::tuple<float, double>),
    (std::tuple<float, int16_t>),
    (std::tuple<float, int32_t>),
    (std::tuple<float, int64_t>),
    (std::tuple<float, uint8_t>),
    (std::tuple<float, uint16_t>),
    (std::tuple<float, uint32_t>),
    (std::tuple<float, uint64_t>),
    (std::tuple<double, float>),
    (std::tuple<double, double>),
    (std::tuple<double, int16_t>),
    (std::tuple<double, int32_t>),
    (std::tuple<double, int64_t>),
    (std::tuple<double, uint8_t>),
    (std::tuple<double, uint16_t>),
    (std::tuple<double, uint32_t>),
    (std::tuple<double, uint64_t>),
    (std::tuple<int16_t, float>),
    (std::tuple<int16_t, double>),
    (std::tuple<int16_t, int16_t>),
    (std::tuple<int16_t, uint8_t>),
    (std::tuple<int32_t, float>),
    (std::tuple<int32_t, double>),
    (std::tuple<int32_t, int32_t>),
    (std::tuple<int32_t, uint8_t>),
    (std::tuple<int64_t, float>),
    (std::tuple<int64_t, double>),
    (std::tuple<int64_t, int64_t>),
    (std::tuple<int64_t, uint8_t>),
    (std::tuple<uint8_t, float>),
    (std::tuple<uint8_t, double>),
    (std::tuple<uint8_t, uint8_t>),
    (std::tuple<uint16_t, float>),
    (std::tuple<uint16_t, double>),
    (std::tuple<uint16_t, uint16_t>),
    (std::tuple<uint16_t, uint8_t>),
    (std::tuple<uint32_t, float>),
    (std::tuple<uint32_t, double>),
    (std::tuple<uint32_t, uint32_t>),
    (std::tuple<uint32_t, uint8_t>),
    (std::tuple<uint64_t, float>),
    (std::tuple<uint64_t, double>),
    (std::tuple<uint64_t, uint64_t>),
    (std::tuple<uint64_t, uint8_t>))
{
  typedef std::tuple_element_t<0, TestType> OutType;
  typedef std::tuple_element_t<1, TestType> InType;

  size_t bps = 8;
  size_t sampleRate = 16000;
  double frequency = 440.0;

  arma::vec t = arma::linspace<arma::vec>(0, sampleRate - 1, sampleRate);
  arma::vec sineWave = arma::sin(2.0 * M_PI * frequency * t / sampleRate);

  arma::Mat<OutType> signal(sampleRate, 1);

  if constexpr (std::is_floating_point_v<OutType>)
  {
    signal = arma::conv_to<arma::Mat<OutType>>::from(0.5 * sineWave);
  }
  else if constexpr (std::is_signed_v<OutType>)
  {
    double halfMax = std::numeric_limits<OutType>::max() * 0.5;
    signal = arma::conv_to<arma::Mat<OutType>>::from(halfMax * sineWave);
  }
  else
  {
    double mid = std::numeric_limits<OutType>::max() / 2.0;
    double quarter = mid / 2.0;
    signal = arma::conv_to<arma::Mat<OutType>>::from(mid + quarter * sineWave);
  }

  AudioOptions saveOpts;
  saveOpts.Format() = FileType::WAV;
  saveOpts.Channels() = 1;
  saveOpts.SampleRate() = sampleRate;
  saveOpts.BitsPerSample() = bps;
  REQUIRE(Save("test_roundtrip.wav", signal, saveOpts) == true);

  arma::Mat<InType> loaded;
  AudioOptions loadOpts = Fatal + WAV;
  REQUIRE(Load("test_roundtrip.wav", loaded, loadOpts) == true);
  REQUIRE(loaded.n_elem == sampleRate);

  // To make our life easier, it would be better to convert back any type that
  // has been loaded to double, and then check if we are still within the range
  // of a double. As long as the conversion is correct we should pass the test.
  arma::mat normalized;
  if constexpr (std::is_floating_point_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded);
  }
  else if constexpr (std::is_signed_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded) /
        std::numeric_limits<InType>::max();
  }
  else
  {
    double mid = std::numeric_limits<InType>::max() / 2.0;
    normalized = (arma::conv_to<arma::mat>::from(loaded) - mid) / mid;
  }

  double meanVal = arma::as_scalar(arma::mean(normalized));
  double minVal = normalized.min();
  double maxVal = normalized.max();

  double tol = 0.10;

  REQUIRE(minVal >= -0.5 - tol);
  REQUIRE(maxVal <= 0.5 + tol);
  REQUIRE(maxVal >= 0.5 - tol);
  REQUIRE(minVal <= -0.5 + tol);
  REQUIRE(std::abs(meanVal) < tol);

  remove("test_roundtrip.wav");
}

TEMPLATE_TEST_CASE("SaveWavCheck16bps", "[LoadSaveTest]",
    (std::tuple<float, float>),
    (std::tuple<float, double>),
    (std::tuple<float, int16_t>),
    (std::tuple<float, int32_t>),
    (std::tuple<float, int64_t>),
    (std::tuple<float, uint8_t>),
    (std::tuple<float, uint16_t>),
    (std::tuple<float, uint32_t>),
    (std::tuple<float, uint64_t>),
    (std::tuple<double, float>),
    (std::tuple<double, double>),
    (std::tuple<double, int16_t>),
    (std::tuple<double, int32_t>),
    (std::tuple<double, int64_t>),
    (std::tuple<double, uint8_t>),
    (std::tuple<double, uint16_t>),
    (std::tuple<double, uint32_t>),
    (std::tuple<double, uint64_t>),
    (std::tuple<int16_t, float>),
    (std::tuple<int16_t, double>),
    (std::tuple<int16_t, int16_t>),
    (std::tuple<int16_t, uint8_t>),
    (std::tuple<int32_t, float>),
    (std::tuple<int32_t, double>),
    (std::tuple<int32_t, int32_t>),
    (std::tuple<int32_t, uint8_t>),
    (std::tuple<int64_t, float>),
    (std::tuple<int64_t, double>),
    (std::tuple<int64_t, int64_t>),
    (std::tuple<int64_t, uint8_t>),
    (std::tuple<uint8_t, float>),
    (std::tuple<uint8_t, double>),
    (std::tuple<uint8_t, uint8_t>),
    (std::tuple<uint16_t, float>),
    (std::tuple<uint16_t, double>),
    (std::tuple<uint16_t, uint16_t>),
    (std::tuple<uint16_t, uint8_t>),
    (std::tuple<uint32_t, float>),
    (std::tuple<uint32_t, double>),
    (std::tuple<uint32_t, uint32_t>),
    (std::tuple<uint32_t, uint8_t>),
    (std::tuple<uint64_t, float>),
    (std::tuple<uint64_t, double>),
    (std::tuple<uint64_t, uint64_t>),
    (std::tuple<uint64_t, uint8_t>))
{
  typedef std::tuple_element_t<0, TestType> OutType;
  typedef std::tuple_element_t<1, TestType> InType;

  size_t bps = 16;
  size_t sampleRate = 16000;
  double frequency = 440.0;

  arma::vec t = arma::linspace<arma::vec>(0, sampleRate - 1, sampleRate);
  arma::vec sineWave = arma::sin(2.0 * M_PI * frequency * t / sampleRate);

  arma::Mat<OutType> signal(sampleRate, 1);

  if constexpr (std::is_floating_point_v<OutType>)
  {
    signal = arma::conv_to<arma::Mat<OutType>>::from(0.5 * sineWave);
  }
  else if constexpr (std::is_signed_v<OutType>)
  {
    double halfMax = std::numeric_limits<OutType>::max() * 0.5;
    signal = arma::conv_to<arma::Mat<OutType>>::from(halfMax * sineWave);
  }
  else
  {
    double mid = std::numeric_limits<OutType>::max() / 2.0;
    double quarter = mid / 2.0;
    signal = arma::conv_to<arma::Mat<OutType>>::from(mid + quarter * sineWave);
  }

  AudioOptions saveOpts;
  saveOpts.Format() = FileType::WAV;
  saveOpts.Channels() = 1;
  saveOpts.SampleRate() = sampleRate;
  saveOpts.BitsPerSample() = bps;
  REQUIRE(Save("test_roundtrip.wav", signal, saveOpts) == true);

  arma::Mat<InType> loaded;
  AudioOptions loadOpts = Fatal + WAV;
  REQUIRE(Load("test_roundtrip.wav", loaded, loadOpts) == true);
  REQUIRE(loaded.n_elem == sampleRate);

  // To make our life easier, it would be better to convert back any type that
  // has been loaded to double, and then check if we are still within the range
  // of a double. As long as the conversion is correct we should pass the test.
  arma::mat normalized;
  if constexpr (std::is_floating_point_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded);
  }
  else if constexpr (std::is_signed_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded) /
        std::numeric_limits<InType>::max();
  }
  else
  {
    double mid = std::numeric_limits<InType>::max() / 2.0;
    normalized = (arma::conv_to<arma::mat>::from(loaded) - mid) / mid;
  }

  double meanVal = arma::as_scalar(arma::mean(normalized));
  double minVal = normalized.min();
  double maxVal = normalized.max();

  double tol = 0.02;

  REQUIRE(minVal >= -0.5 - tol);
  REQUIRE(maxVal <= 0.5 + tol);
  REQUIRE(maxVal >= 0.5 - tol);
  REQUIRE(minVal <= -0.5 + tol);
  REQUIRE(std::abs(meanVal) < tol);

  remove("test_roundtrip.wav");
}

TEMPLATE_TEST_CASE("SaveWavCheck32bps", "[LoadSaveTest]",
    (std::tuple<float, float>),
    (std::tuple<float, double>),
    (std::tuple<float, int16_t>),
    (std::tuple<float, int32_t>),
    (std::tuple<float, int64_t>),
    (std::tuple<float, uint8_t>),
    (std::tuple<float, uint16_t>),
    (std::tuple<float, uint32_t>),
    (std::tuple<float, uint64_t>),
    (std::tuple<double, float>),
    (std::tuple<double, double>),
    (std::tuple<double, int16_t>),
    (std::tuple<double, int32_t>),
    (std::tuple<double, int64_t>),
    (std::tuple<double, uint8_t>),
    (std::tuple<double, uint16_t>),
    (std::tuple<double, uint32_t>),
    (std::tuple<double, uint64_t>),
    (std::tuple<int16_t, float>),
    (std::tuple<int16_t, double>),
    (std::tuple<int16_t, int16_t>),
    (std::tuple<int16_t, uint8_t>),
    (std::tuple<int32_t, float>),
    (std::tuple<int32_t, double>),
    (std::tuple<int32_t, int32_t>),
    (std::tuple<int32_t, uint8_t>),
    (std::tuple<int64_t, float>),
    (std::tuple<int64_t, double>),
    (std::tuple<int64_t, int64_t>),
    (std::tuple<int64_t, uint8_t>),
    (std::tuple<uint8_t, float>),
    (std::tuple<uint8_t, double>),
    (std::tuple<uint8_t, uint8_t>),
    (std::tuple<uint16_t, float>),
    (std::tuple<uint16_t, double>),
    (std::tuple<uint16_t, uint16_t>),
    (std::tuple<uint16_t, uint8_t>),
    (std::tuple<uint32_t, float>),
    (std::tuple<uint32_t, double>),
    (std::tuple<uint32_t, uint32_t>),
    (std::tuple<uint32_t, uint8_t>),
    (std::tuple<uint64_t, float>),
    (std::tuple<uint64_t, double>),
    (std::tuple<uint64_t, uint64_t>),
    (std::tuple<uint64_t, uint8_t>))
{
  typedef std::tuple_element_t<0, TestType> OutType;
  typedef std::tuple_element_t<1, TestType> InType;

  size_t bps = 32;
  size_t sampleRate = 16000;
  double frequency = 440.0;

  arma::vec t = arma::linspace<arma::vec>(0, sampleRate - 1, sampleRate);
  arma::vec sineWave = arma::sin(2.0 * M_PI * frequency * t / sampleRate);

  arma::Mat<OutType> signal(sampleRate, 1);

  if constexpr (std::is_floating_point_v<OutType>)
  {
    signal = arma::conv_to<arma::Mat<OutType>>::from(0.5 * sineWave);
  }
  else if constexpr (std::is_signed_v<OutType>)
  {
    double halfMax = std::numeric_limits<OutType>::max() * 0.5;
    signal = arma::conv_to<arma::Mat<OutType>>::from(halfMax * sineWave);
  }
  else
  {
    double mid = std::numeric_limits<OutType>::max() / 2.0;
    double quarter = mid / 2.0;
    signal = arma::conv_to<arma::Mat<OutType>>::from(mid + quarter * sineWave);
  }

  AudioOptions saveOpts;
  saveOpts.Format() = FileType::WAV;
  saveOpts.Channels() = 1;
  saveOpts.SampleRate() = sampleRate;
  saveOpts.BitsPerSample() = bps;
  REQUIRE(Save("test_roundtrip.wav", signal, saveOpts) == true);

  arma::Mat<InType> loaded;
  AudioOptions loadOpts = Fatal + WAV;
  REQUIRE(Load("test_roundtrip.wav", loaded, loadOpts) == true);
  REQUIRE(loaded.n_elem == sampleRate);

  // To make our life easier, it would be better to convert back any type that
  // has been loaded to double, and then check if we are still within the range
  // of a double. As long as the conversion is correct we should pass the test.
  arma::mat normalized;
  if constexpr (std::is_floating_point_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded);
  }
  else if constexpr (std::is_signed_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded) /
        std::numeric_limits<InType>::max();
  }
  else
  {
    double mid = std::numeric_limits<InType>::max() / 2.0;
    normalized = (arma::conv_to<arma::mat>::from(loaded) - mid) / mid;
  }

  double meanVal = arma::as_scalar(arma::mean(normalized));
  double minVal = normalized.min();
  double maxVal = normalized.max();

  double tol = 0.02;

  REQUIRE(minVal >= -0.5 - tol);
  REQUIRE(maxVal <= 0.5 + tol);
  REQUIRE(maxVal >= 0.5 - tol);
  REQUIRE(minVal <= -0.5 + tol);
  REQUIRE(std::abs(meanVal) < tol);

  remove("test_roundtrip.wav");
}

TEMPLATE_TEST_CASE("SaveWavCheck64bps", "[LoadSaveTest]",
    (std::tuple<float, float>),
    (std::tuple<float, double>),
    (std::tuple<float, int16_t>),
    (std::tuple<float, int32_t>),
    (std::tuple<float, int64_t>),
    (std::tuple<float, uint8_t>),
    (std::tuple<float, uint16_t>),
    (std::tuple<float, uint32_t>),
    (std::tuple<float, uint64_t>),
    (std::tuple<double, float>),
    (std::tuple<double, double>),
    (std::tuple<double, int16_t>),
    (std::tuple<double, int32_t>),
    (std::tuple<double, int64_t>),
    (std::tuple<double, uint8_t>),
    (std::tuple<double, uint16_t>),
    (std::tuple<double, uint32_t>),
    (std::tuple<double, uint64_t>),
    (std::tuple<int16_t, float>),
    (std::tuple<int16_t, double>),
    (std::tuple<int16_t, int16_t>),
    (std::tuple<int16_t, uint8_t>),
    (std::tuple<int32_t, float>),
    (std::tuple<int32_t, double>),
    (std::tuple<int32_t, int32_t>),
    (std::tuple<int32_t, uint8_t>),
    (std::tuple<int64_t, float>),
    (std::tuple<int64_t, double>),
    (std::tuple<int64_t, int64_t>),
    (std::tuple<int64_t, uint8_t>),
    (std::tuple<uint8_t, float>),
    (std::tuple<uint8_t, double>),
    (std::tuple<uint8_t, uint8_t>),
    (std::tuple<uint16_t, float>),
    (std::tuple<uint16_t, double>),
    (std::tuple<uint16_t, uint16_t>),
    (std::tuple<uint16_t, uint8_t>),
    (std::tuple<uint32_t, float>),
    (std::tuple<uint32_t, double>),
    (std::tuple<uint32_t, uint32_t>),
    (std::tuple<uint32_t, uint8_t>),
    (std::tuple<uint64_t, float>),
    (std::tuple<uint64_t, double>),
    (std::tuple<uint64_t, uint64_t>),
    (std::tuple<uint64_t, uint8_t>))
{
  typedef std::tuple_element_t<0, TestType> OutType;
  typedef std::tuple_element_t<1, TestType> InType;

  size_t bps = 64;
  size_t sampleRate = 16000;
  double frequency = 440.0;

  arma::vec t = arma::linspace<arma::vec>(0, sampleRate - 1, sampleRate);
  arma::vec sineWave = arma::sin(2.0 * M_PI * frequency * t / sampleRate);

  arma::Mat<OutType> signal(sampleRate, 1);

  if constexpr (std::is_floating_point_v<OutType>)
  {
    signal = arma::conv_to<arma::Mat<OutType>>::from(0.5 * sineWave);
  }
  else if constexpr (std::is_signed_v<OutType>)
  {
    double halfMax = std::numeric_limits<OutType>::max() * 0.5;
    signal = arma::conv_to<arma::Mat<OutType>>::from(halfMax * sineWave);
  }
  else
  {
    double mid = std::numeric_limits<OutType>::max() / 2.0;
    double quarter = mid / 2.0;
    signal = arma::conv_to<arma::Mat<OutType>>::from(mid + quarter * sineWave);
  }

  AudioOptions saveOpts;
  saveOpts.Format() = FileType::WAV;
  saveOpts.Channels() = 1;
  saveOpts.SampleRate() = sampleRate;
  saveOpts.BitsPerSample() = bps;
  REQUIRE(Save("test_roundtrip.wav", signal, saveOpts) == true);

  arma::Mat<InType> loaded;
  AudioOptions loadOpts = Fatal + WAV;
  REQUIRE(Load("test_roundtrip.wav", loaded, loadOpts) == true);
  REQUIRE(loaded.n_elem == sampleRate);

  // To make our life easier, it would be better to convert back any type that
  // has been loaded to double, and then check if we are still within the range
  // of a double. As long as the conversion is correct we should pass the test.
  arma::mat normalized;
  if constexpr (std::is_floating_point_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded);
  }
  else if constexpr (std::is_signed_v<InType>)
  {
    normalized = arma::conv_to<arma::mat>::from(loaded) /
        std::numeric_limits<InType>::max();
  }
  else
  {
    double mid = std::numeric_limits<InType>::max() / 2.0;
    normalized = (arma::conv_to<arma::mat>::from(loaded) - mid) / mid;
  }

  double meanVal = arma::as_scalar(arma::mean(normalized));
  double minVal = normalized.min();
  double maxVal = normalized.max();

  double tol = 0.02;

  REQUIRE(minVal >= -0.5 - tol);
  REQUIRE(maxVal <= 0.5 + tol);
  REQUIRE(maxVal >= 0.5 - tol);
  REQUIRE(minVal <= -0.5 + tol);
  REQUIRE(std::abs(meanVal) < tol);

  remove("test_roundtrip.wav");
}

#endif // MLPACK_DISABLE_DR_LIBS

#ifndef MLPACK_DISABLE_HTTPLIB

/**
 * Test that DownloadFile() downloads a file to a user-specified destination.
 */
TEST_CASE("DownloadFileTest", "[LoadSaveTest]")
{
  std::string dest = "test_download_iris.csv";
  remove(dest.c_str());

  REQUIRE(DownloadFile("https://datasets.mlpack.org/iris.csv", dest) == true);
  REQUIRE(std::filesystem::exists(dest));
  REQUIRE(std::filesystem::file_size(dest) > 0);

  arma::mat data;
  REQUIRE(Load(dest, data) == true);
  REQUIRE(data.n_rows == 4);
  REQUIRE(data.n_cols == 150);

  remove(dest.c_str());
}

/**
 * Test that Load() with a URL uses the cache, the first call downloads, the
 * second call uses the cache.
 */
TEST_CASE("LoadURLCacheTest", "[LoadSaveTest]")
{
  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedFile =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "iris.csv").string();

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());

  // Download and cache.
  arma::mat data1;
  REQUIRE(Load("https://datasets.mlpack.org/iris.csv", data1, Fatal) == true);
  REQUIRE(data1.n_rows == 4);
  REQUIRE(data1.n_cols == 150);

  REQUIRE(std::filesystem::exists(manifestPath));
  REQUIRE(std::filesystem::exists(cachedFile));

  auto mtime1 = std::filesystem::last_write_time(cachedFile);

  // Use the cache instead of download.
  arma::mat data2;
  REQUIRE(Load("https://datasets.mlpack.org/iris.csv", data2, Fatal) == true);
  REQUIRE(data2.n_rows == 4);
  REQUIRE(data2.n_cols == 150);

  auto mtime2 = std::filesystem::last_write_time(cachedFile);
  REQUIRE(mtime1 == mtime2);

  REQUIRE(arma::approx_equal(data1, data2, "absdiff", 1e-10));

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());
}

/**
 * Test that the directories of the URL are kept in the cache path.
 */
TEST_CASE("CacheURLSubdirectoryTest", "[LoadSaveTest]")
{
  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedFile =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" / "images" /
      "mlpack-favicon.png").string();

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());

  std::string filename;
  REQUIRE(DownloadFileWithCache(
      "https://datasets.mlpack.org/images/mlpack-favicon.png", filename));
  REQUIRE(filename == cachedFile);
  REQUIRE(std::filesystem::exists(cachedFile));

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());
}

/**
 * Test that GetCacheDir() creates the directory and returns a valid path.
 */
TEST_CASE("GetCacheDirTest", "[LoadSaveTest]")
{
  const std::string dir = GetCacheDir();
  REQUIRE(!dir.empty());
  REQUIRE(std::filesystem::is_directory(dir));
}

/**
 * Test LoadManifest/SaveManifest.
 */
TEST_CASE("ManifestLoadSave", "[LoadSaveTest]")
{
  const std::string cacheDir = GetCacheDir();
  const std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();

  remove(manifestPath.c_str());

  CacheManifest manifest;
  manifest["https://example.com/a.csv"] =
      std::make_tuple("\"etag-a\"", (size_t) 100, cacheDir + "/a.csv");
  manifest["https://example.com/b.csv"] =
      std::make_tuple("\"etag-b\"", (size_t) 200, cacheDir + "/b.csv");

  REQUIRE(SaveManifest(cacheDir, manifest) == true);

  CacheManifest loaded;
  REQUIRE(LoadManifest(cacheDir, loaded) == true);
  REQUIRE(loaded.size() == 2);

  REQUIRE(loaded.count("https://example.com/a.csv") == 1);
  REQUIRE(std::get<0>(loaded["https://example.com/a.csv"]) == "\"etag-a\"");
  REQUIRE(std::get<1>(loaded["https://example.com/a.csv"]) == 100);

  REQUIRE(loaded.count("https://example.com/b.csv") == 1);
  REQUIRE(std::get<0>(loaded["https://example.com/b.csv"]) == "\"etag-b\"");
  REQUIRE(std::get<1>(loaded["https://example.com/b.csv"]) == 200);

  remove(manifestPath.c_str());
}

/**
 * Test cache invalidation and tampering with the manifest (wrong ETag and size).
 * The next Load() function call with the same URL must detect the mismatch
 * therefore re-downloading the data.
 */
TEST_CASE("CacheInvalidationTest", "[LoadSaveTest]")
{
  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedFile =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "iris.csv").string();

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());

  arma::mat originalData;
  REQUIRE(Load("https://datasets.mlpack.org/iris.csv", originalData,
      Fatal) == true);
  REQUIRE(originalData.n_rows == 4);
  REQUIRE(originalData.n_cols == 150);
  REQUIRE(std::filesystem::exists(manifestPath));
  REQUIRE(std::filesystem::exists(cachedFile));

  // Change the ETag and the size
  CacheManifest manifest;
  REQUIRE(LoadManifest(cacheDir, manifest) == true);
  REQUIRE(manifest.count("https://datasets.mlpack.org/iris.csv") == 1);
  manifest["https://datasets.mlpack.org/iris.csv"] =
      std::make_tuple("\"fake-etag-corrupted\"", (size_t) 42, cachedFile);
  REQUIRE(SaveManifest(cacheDir, manifest) == true);

  // Also change the data, this might not be necessary.
  std::ofstream out(cachedFile, std::ios::trunc);
  REQUIRE(out.is_open());
  out << "this,is,corrupted,data\n1,2,3,4\n";

  arma::mat reloadedData;
  REQUIRE(Load("https://datasets.mlpack.org/iris.csv", reloadedData,
      Fatal) == true);
  REQUIRE(reloadedData.n_rows == 4);
  REQUIRE(reloadedData.n_cols == 150);

  // Check that the downloaded data is equal to the original loaded data.
  REQUIRE(arma::approx_equal(originalData, reloadedData, "absdiff", 1e-10));

  remove(cachedFile.c_str());
  remove(manifestPath.c_str());
}

#ifdef MLPACK_USE_ZLIB

/**
 * Test IsGzipFile() with a real .gz file and a plain .csv file.
 */
TEST_CASE("IsGzipFileTest", "[LoadSaveTest]")
{
  std::string gzDest = "test_gzip_detect.csv.gz";
  remove(gzDest.c_str());
  REQUIRE(DownloadFile("https://datasets.mlpack.org/avocado.csv.gz",
      gzDest) == true);
  REQUIRE(IsGzipFile(gzDest) == true);
  remove(gzDest.c_str());

  std::string csvDest = "test_gzip_detect.csv";
  remove(csvDest.c_str());
  REQUIRE(DownloadFile("https://datasets.mlpack.org/iris.csv",
      csvDest) == true);
  REQUIRE(IsGzipFile(csvDest) == false);
  remove(csvDest.c_str());
}

/**
 * Test DecompressGzFile() on a downloaded .gz file.
 */
TEST_CASE("DecompressGzFileDownloadTest", "[LoadSaveTest]")
{
  std::string gzFile = "test_decompress.csv.gz";
  std::string csvFile = "test_decompress.csv";
  remove(gzFile.c_str());
  remove(csvFile.c_str());

  REQUIRE(DownloadFile("https://datasets.mlpack.org/avocado.csv.gz",
      gzFile) == true);
  REQUIRE(IsGzipFile(gzFile) == true);

  REQUIRE_NOTHROW(DecompressGzFile(gzFile, csvFile));
  REQUIRE(std::filesystem::exists(csvFile));
  REQUIRE(std::filesystem::file_size(csvFile) > 0);

  arma::mat data;
  REQUIRE(Load(csvFile, data) == true);
  REQUIRE(data.n_rows > 0);
  REQUIRE(data.n_cols > 0);

  remove(gzFile.c_str());
  remove(csvFile.c_str());
}

/**
 * Test that Load() with a .csv.gz URL works transparently.
 */
TEST_CASE("LoadGzipCSVFromURL", "[LoadSaveTest]")
{
  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedFile =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv").string();
  std::string cachedGz =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv.gz").string();
  remove(cachedFile.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());

  arma::mat data;
  REQUIRE(Load("https://datasets.mlpack.org/avocado.csv.gz", data,
      Fatal) == true);
  REQUIRE(data.n_rows > 0);
  REQUIRE(data.n_cols > 0);

  REQUIRE(std::filesystem::exists(cachedFile));
  REQUIRE(std::filesystem::exists(cachedGz));

  remove(cachedFile.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());
}

/**
 * Download a .gz file, decompress it manually, load the result, then load the
 * same .gz URL through Load() (full auto-decompress pipeline), and verify that
 * both produce identical matrices.
 */
TEST_CASE("GzipVsUncompressedDownloadTest", "[LoadSaveTest]")
{
  std::string gzFile = "test_gz_vs_csv.csv.gz";
  std::string csvFile = "test_gz_vs_csv.csv";
  remove(gzFile.c_str());
  remove(csvFile.c_str());

  REQUIRE(DownloadFile("https://datasets.mlpack.org/avocado.csv.gz",
      gzFile) == true);
  REQUIRE_NOTHROW(DecompressGzFile(gzFile, csvFile));

  arma::mat dataFromManual;
  REQUIRE(Load(csvFile, dataFromManual) == true);
  REQUIRE(dataFromManual.n_rows > 0);
  REQUIRE(dataFromManual.n_cols > 0);

  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedCsv =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv").string();
  std::string cachedGz =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv.gz").string();
  remove(cachedCsv.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());

  arma::mat dataFromPipeline;
  REQUIRE(Load("https://datasets.mlpack.org/avocado.csv.gz", dataFromPipeline,
      Fatal) == true);

  REQUIRE(dataFromManual.n_rows == dataFromPipeline.n_rows);
  REQUIRE(dataFromManual.n_cols == dataFromPipeline.n_cols);
  REQUIRE(arma::approx_equal(dataFromManual, dataFromPipeline,
      "absdiff", 1e-10));

  remove(gzFile.c_str());
  remove(csvFile.c_str());
  remove(cachedCsv.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());
}

/**
 * Test that caching works with .gz files: second load uses the cache.
 */
TEST_CASE("GzipCacheTest", "[LoadSaveTest]")
{
  std::string cacheDir = GetCacheDir();
  std::string manifestPath =
      (std::filesystem::path(cacheDir) / "cache_manifest.csv").string();
  std::string cachedFile =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv").string();
  std::string cachedGz =
      (std::filesystem::path(cacheDir) / "datasets.mlpack.org" /
      "avocado.csv.gz").string();
  remove(cachedFile.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());

  arma::mat data1;
  REQUIRE(Load("https://datasets.mlpack.org/avocado.csv.gz", data1,
      Fatal) == true);
  REQUIRE(std::filesystem::exists(cachedFile));

  auto mtime1 = std::filesystem::last_write_time(cachedFile);
  auto mtimeGz1 = std::filesystem::last_write_time(cachedGz);

  arma::mat data2;
  REQUIRE(Load("https://datasets.mlpack.org/avocado.csv.gz", data2,
      Fatal) == true);

  auto mtime2 = std::filesystem::last_write_time(cachedFile);
  auto mtimeGz2 = std::filesystem::last_write_time(cachedGz);
  REQUIRE(mtime1 == mtime2);
  REQUIRE(mtimeGz1 == mtimeGz2);

  REQUIRE(arma::approx_equal(data1, data2, "absdiff", 1e-10));

  remove(cachedFile.c_str());
  remove(cachedGz.c_str());
  remove(manifestPath.c_str());
}


/**
 * Helper: create a CSV string and compress it to a .gz file using zlib.
 */
inline void CreateGzipCSV(const std::string& gzPath, const std::string& csv)
{
  gzFile gz = gzopen(gzPath.c_str(), "wb");
  REQUIRE(gz != nullptr);
  int written = gzwrite(gz, csv.data(), csv.size());
  REQUIRE(written == (int) csv.size());
  gzclose(gz);
}

/**
 * Test DecompressGzFile() (the standalone zlib-based decompressor).
 */
TEST_CASE("DecompressGzFileTest", "[LoadSaveTest][tiny]")
{
  std::string csv = "1,2,3\n4,5,6\n7,8,9\n";
  std::string gzPath = "test_decompress_gz.csv.gz";
  std::string csvPath = "test_decompress_gz.csv";
  remove(gzPath.c_str());
  remove(csvPath.c_str());

  CreateGzipCSV(gzPath, csv);
  REQUIRE(IsGzipFile(gzPath));
  REQUIRE_NOTHROW(DecompressGzFile(gzPath, csvPath));

  REQUIRE(std::filesystem::exists(csvPath));
  std::ifstream in(csvPath);
  std::string content((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  REQUIRE(content == csv);

  remove(gzPath.c_str());
  remove(csvPath.c_str());
}

/**
 * Test that Load() can transparently load a local .csv.gz file.
 */
TEST_CASE("LoadLocalGzipCSVTest", "[LoadSaveTest][tiny]")
{
  std::string csv = "1,2,3\n4,5,6\n7,8,9\n";
  std::string gzPath = "test_load_local.csv.gz";
  remove(gzPath.c_str());

  CreateGzipCSV(gzPath, csv);

  arma::mat data;
  REQUIRE(Load(gzPath, data) == true);
  REQUIRE(data.n_rows == 3);
  REQUIRE(data.n_cols == 3);
  REQUIRE(data(0, 0) == Approx(1.0));
  REQUIRE(data(2, 2) == Approx(9.0));

  remove(gzPath.c_str());
}

/**
 * Test that IsGzipFile() returns false for a plain (non-gzip) file.
 */
TEST_CASE("IsGzipFilePlainFileTest", "[LoadSaveTest][tiny]")
{
  std::string path = "test_plain.csv";
  remove(path.c_str());

  std::ofstream out(path);
  out << "1,2,3\n4,5,6\n";
  out.close();

  REQUIRE(IsGzipFile(path) == false);

  remove(path.c_str());
}

/**
 * Test that IsGzipFile() returns false for a non-existent file.
 */
TEST_CASE("IsGzipFileMissingFileTest", "[LoadSaveTest][tiny]")
{
  REQUIRE(IsGzipFile("does_not_exist.csv.gz") == false);
}

#endif // MLPACK_USE_ZLIB

#endif
