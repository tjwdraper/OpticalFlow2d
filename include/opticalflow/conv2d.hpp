#ifndef CONV_2D_HPP
#define CONV_2D_HPP

#include "Field.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

///////////////////////////////////////////////////////////////////////////////////////////////////
// Separable 2d convolution
///////////////////////////////////////////////////////////////////////////////////////////////////
namespace opticalflow {
    class separableConv2d {
        public:
            // Constructors and deconstructors
            separableConv2d(const dim dimin) : 
                _dimin(dimin),
                _stride(1, dimin.x),
                _size(dimin.x*dimin.y),
                _weightsX(dimin.x),
                _weightsY(dimin.y) {

                // Check convolution dimensions
                if (dimin.x == 0 || dimin.y == 0)
                    throw std::runtime_error("In separableConv2d(const dim), convolution dimensions must be non-zero.");

                if (dimin.x % 2 == 0 || dimin.y % 2 == 0)
                    throw std::runtime_error("In separableConv2d(const dim), convolution dimensions must be odd.");
            }
            virtual ~separableConv2d() = default;

            // Apply convolution
            template<typename T>
            void convolute(opticalflow::Field<T>& fin) const {
                const dim dimin = fin.getDimensions();

                // Convolution centers
                const std::size_t cX = _dimin.x / 2;
                const std::size_t cY = _dimin.y / 2;

                // Apply convolution in y-direction
                opticalflow::Field<T> intermediate(dimin);

                for (std::size_t i = 0; i < dimin.x; ++i) {
                    for (std::size_t j = 0; j < dimin.y; ++j) {
                        T val{};

                        for (std::size_t kj = 0; kj < _dimin.y; ++kj) {
                            long jj = static_cast<long>(j) + static_cast<long>(kj) - static_cast<long>(cY);

                            // Clip to boundary
                            if (jj < 0) {jj = 0;}
                            if (jj > dimin.y-1) {jj = dimin.y-1;}

                            val += fin.at(i, static_cast<std::size_t>(jj)) * _weightsY[kj];
                        }

                        intermediate.set(val, i, j);
                    }
                }

                // Apply convolution in x-direction
                opticalflow::Field<T> result(dimin);
                
                for (std::size_t i = 0; i < dimin.x; ++i) {
                    for (std::size_t j = 0; j < dimin.y; ++j) {
                        T val{};

                        for (std::size_t ki = 0; ki < _dimin.x; ++ki) {
                            long ii = static_cast<long>(i) + static_cast<long>(ki) - static_cast<long>(cX);

                            // Clip to boundary
                            if (ii < 0) {ii = 0;}
                            if (ii > dimin.x-1) {ii = dimin.x-1;}

                            val += intermediate.at(static_cast<std::size_t>(ii), j) * _weightsX[ki];
                        }

                        result.set(val, i, j);
                    }
                }
                fin = std::move(result);
            }
            

        protected:
            void normalizeWeights() {
                double sumX = std::accumulate(_weightsX.begin(), _weightsX.end(), 0.0);
                for (auto& elem : _weightsX)
                    elem /= sumX;
                
                double sumY = std::accumulate(_weightsY.begin(), _weightsY.end(), 0.0);
                for (auto& elem : _weightsY)
                    elem /= sumY;
            }

            dim _dimin;
            dim _stride;
            std::size_t _size;

            std::vector<double> _weightsX;
            std::vector<double> _weightsY;
    };

    class averageConv2d : public separableConv2d {
        public:
            averageConv2d(const dim dimin) : separableConv2d(dimin) {
                std::fill(_weightsX.begin(), _weightsX.end(), 1.0);
                std::fill(_weightsY.begin(), _weightsY.end(), 1.0);

                normalizeWeights();
            }
            ~averageConv2d() = default;
    };

    class gaussianConv2d : public separableConv2d {
        public:
            // Constructors and deconstructors
            gaussianConv2d(const dim dimin, const vector2d sigma) : separableConv2d(dimin), _sigma(sigma) {
                if (sigma.x <= 0.0 || sigma.y <= 0.0)
                    throw std::runtime_error("In gaussianConv2d(const dim, const vector2d), sigma must be positive.");

                _weightsX = gaussianWeights(dimin.x, sigma.x);
                _weightsY = gaussianWeights(dimin.y, sigma.y);

                normalizeWeights();
            }
            gaussianConv2d(const vector2d sigma) : gaussianConv2d(dim(2*static_cast<std::size_t>(std::ceil(3.0 * sigma.x)) + 1), sigma) {}
            virtual ~gaussianConv2d() = default;

            //  Getters and setters
            vector2d get_sigma() const {return _sigma;}

        private:
            std::vector<double> gaussianWeights(std::size_t n, double sigma) {
                std::vector<double> weights(n);

                const double c = static_cast<double>(n-1) / 2.0;

                for (std::size_t i = 0; i < n; ++i) {
                    double x = static_cast<double>(i) - c;
                    weights[i] = std::exp(-x*x / (2.0 * sigma * sigma));
                }

                return weights;
            }

            vector2d _sigma;
    };
}

#endif
