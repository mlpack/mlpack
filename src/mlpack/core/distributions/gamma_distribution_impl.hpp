/**
 * @file core/distributions/gamma_distribution_impl.hpp
 * @author Yannis Mentekidis
 * @author Rohan Raj
 *
 * Implementation of the methods of GammaDistribution.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_CORE_DISTRIBUTIONS_GAMMA_DISTRIBUTION_IMPL_HPP
#define MLPACK_CORE_DISTRIBUTIONS_GAMMA_DISTRIBUTION_IMPL_HPP

#include "gamma_distribution.hpp"

namespace mlpack {

template<typename MatType>
inline GammaDistribution<MatType>::GammaDistribution(
    const size_t dimensionality)
{
  // Initialize distribution.
  alpha.zeros(dimensionality);
  beta.zeros(dimensionality);
}

template<typename MatType>
inline GammaDistribution<MatType>::GammaDistribution(const MatType& data,
                                                     const ElemType tol)
{
  Train(data, tol);
}

template<typename MatType>
inline GammaDistribution<MatType>::GammaDistribution(const VecType& alpha,
                                                     const VecType& beta)
{
  if (beta.n_elem != alpha.n_elem)
    throw std::runtime_error("Alpha and beta vector dimensions mismatch.");

  this->alpha = alpha;
  this->beta = beta;
}

// Returns true if computation converged.
template<typename MatType>
inline bool GammaDistribution<MatType>::Converged(const ElemType aOld,
                                                  const ElemType aNew,
                                                  const ElemType tol)
{
  return (std::abs(aNew - aOld) / aNew) < tol;
}

// Fits an alpha and beta parameter to each dimension of the data.
template<typename MatType>
inline void GammaDistribution<MatType>::Train(const MatType& rdata,
                                              const ElemType tol)
{
  // If fittingSet is empty, nothing to do.
  if (rdata.is_empty())
    return;

  // Calculate log(mean(x)) and mean(log(x)) of each dataset row.
  const VecType meanLogxVec = mean(log(rdata), 1);
  const VecType meanxVec = mean(rdata, 1);
  const VecType logMeanxVec = log(meanxVec);

  // Call the statistics-only GammaDistribution::Train() function to fit the
  // parameters. That function does all the work so we're done.
  Train(logMeanxVec, meanLogxVec, meanxVec, tol);
}

// Fits an alpha and beta parameter according to observation probabilities.
template<typename MatType>
inline void GammaDistribution<MatType>::Train(const MatType& rdata,
                                              const VecType& probabilities,
                                              const ElemType tol)
{
  // If fittingSet is empty, nothing to do.
  if (rdata.is_empty())
    return;

  VecType meanLogxVec(rdata.n_rows);
  VecType meanxVec(rdata.n_rows);
  VecType logMeanxVec(rdata.n_rows);

  for (size_t i = 0; i < rdata.n_cols; ++i)
  {
    meanLogxVec += probabilities(i) * log(rdata.col(i));
    meanxVec += probabilities(i) * rdata.col(i);
  }

  ElemType totProbability = accu(probabilities);

  meanLogxVec /= totProbability;
  meanxVec /= totProbability;
  logMeanxVec = log(meanxVec);

  // Call the statistics-only GammaDistribution::Train() function to fit the
  // parameters. That function does all the work so we're done.
  Train(logMeanxVec, meanLogxVec, meanxVec, tol);
}

// Fits an alpha and beta parameter to each dimension of the data.
template<typename MatType>
inline void GammaDistribution<MatType>::Train(const VecType& logMeanxVec,
                                              const VecType& meanLogxVec,
                                              const VecType& meanxVec,
                                              const ElemType tol)
{
  using std::log;

  // Number of dimensions of gamma distribution.
  size_t ndim = logMeanxVec.n_rows;

  // Sanity check - all vectors are same size.
  if (logMeanxVec.n_rows != meanLogxVec.n_rows ||
      logMeanxVec.n_rows != meanxVec.n_rows)
    throw std::runtime_error("Statistic vectors must be of the same size.");

  // Allocate space for alphas and betas (Assume independent rows).
  alpha.set_size(ndim);
  beta.set_size(ndim);

  // Treat each dimension (i.e. row) independently.
  for (size_t row = 0; row < ndim; ++row)
  {
    // Statistics for this row.
    const ElemType meanLogx = meanLogxVec(row);
    const ElemType meanx = meanxVec(row);
    const ElemType logMeanx = logMeanxVec(row);

    // Starting point for Generalized Newton.
    ElemType aEst = 0.5 / (logMeanx - meanLogx);
    ElemType aOld;

    // Newton's method: In each step, make an update to aEst. If value didn't
    // change much (abs(aNew - aEst) / aEst < tol), then stop.
    do
    {
      // Needed for convergence test.
      aOld = aEst;

      // Calculate new value for alpha.
      ElemType nominator = meanLogx - logMeanx + std::log(aEst) - Digamma(aEst);
      ElemType denominator = std::pow(aEst, 2) * (1 / aEst - Trigamma(aEst));

      // Protect against division by 0.
      if (denominator == 0)
        throw std::logic_error("GammaDistribution::Train() attempted division"
            " by 0.");

      aEst = 1.0 / ((1.0 / aEst) + nominator / denominator);

      // Protect against nan values (aEst will be passed to logarithm).
      if (aEst <= 0)
        throw std::logic_error("GammaDistribution::Train(): estimated invalid "
            "negative value for parameter alpha!");
    } while (!Converged(aEst, aOld, tol) && !std::isnan(aEst));

    alpha(row) = aEst;
    beta(row) = meanx / aEst;
  }
}

// Returns the probability of the provided observations.
template<typename MatType>
inline void GammaDistribution<MatType>::Probability(
    const MatType& observations,
    VecType& probabilities) const
{
  LogProbability(observations, probabilities);
  probabilities = exp(probabilities);
}

// Return the probability of the given observation.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::Probability(const VecType& x) const
{
  return std::exp(LogProbability(x));
}

// Returns the probability of one observation (x) for one of the Gamma's
// dimensions.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::Probability(ElemType x, size_t dim) const
{
  return std::exp(LogProbability(x, dim));
}

// Returns the log probability of the provided observations.
template<typename MatType>
inline void GammaDistribution<MatType>::LogProbability(
    const MatType& observations,
    VecType& logProbabilities) const
{
  size_t numObs = observations.n_cols;

  // Set all equal to 0 (addition neutral).
  logProbabilities.zeros(numObs);

  // Compute the log of the denominator only once for each dimension.
  VecType logDenominators(alpha.n_elem);
  for (size_t d = 0; d < alpha.n_elem; ++d)
    logDenominators(d) = LogDenominator(d);

  // Compute log probability of each observation.
  for (size_t i = 0; i < numObs; ++i)
  {
    for (size_t d = 0; d < observations.n_rows; ++d)
    {
      logProbabilities(i) += LogNumerator(observations(d, i), d) -
          logDenominators(d);
    }
  }
}

// Return the log-probability of the given observation.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::LogProbability(const VecType& x) const
{
  ElemType logProb = 0.0;
  for (size_t d = 0; d < Dimensionality(); ++d)
    logProb += LogProbability(x[d], d);
  return logProb;
}

// Returns the log probability of one observation (x) for one of the Gamma's
// dimensions.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::LogProbability(ElemType x, size_t dim) const
{
  return LogNumerator(x, dim) - LogDenominator(dim);
}

// Returns the log of x^(alpha - 1) * e^(-x / beta) for the given dimension.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::LogNumerator(ElemType x, const size_t dim) const
{
  // When alpha is 1 the power term is always 1, but computing its logarithm
  // would give 0 * log(0) = NaN for x = 0.
  if (alpha(dim) == ElemType(1))
    return -x / beta(dim);

  return (alpha(dim) - 1) * std::log(x) - x / beta(dim);
}

// Returns the log of Gamma(alpha) * beta^alpha for the given dimension.
template<typename MatType>
inline typename GammaDistribution<MatType>::ElemType
GammaDistribution<MatType>::LogDenominator(const size_t dim) const
{
  // An untrained distribution has alpha = beta = 0.  Gamma(0) is infinite and
  // beta^0 is 1, but computing the logarithm of beta^0 would give
  // 0 * log(0) = NaN.
  if (alpha(dim) == ElemType(0))
    return std::numeric_limits<ElemType>::infinity();

  return std::lgamma(alpha(dim)) + alpha(dim) * std::log(beta(dim));
}

// Returns a gamma-random d-dimensional vector.
template<typename MatType>
inline typename GammaDistribution<MatType>::VecType
GammaDistribution<MatType>::Random() const
{
  VecType randVec(alpha.n_elem);

  for (size_t d = 0; d < alpha.n_elem; ++d)
  {
    std::gamma_distribution<ElemType> dist(alpha(d), beta(d));
    // Use the mlpack random object.
    randVec(d) = dist(RandGen());
  }

  return randVec;
}

} // namespace mlpack

#endif
