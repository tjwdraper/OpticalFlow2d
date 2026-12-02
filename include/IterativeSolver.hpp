#ifndef ITERATIVE_SOLVER_HPP
#define ITERATIVE_SOLVER_HPP

#include "coord2d.hpp"
#include "conv2d.hpp"
#include "gradients.hpp"
#include "Field.hpp"
#include "registrationConfiguration.hpp"

#include <memory>

// The interface for the iterative solver
class IterativeSolverStrategy {
    protected:
        solverParameters _solverParameters;

    public:
        IterativeSolverStrategy(const solverParameters& parameters) : _solverParameters(parameters) {}
        virtual ~IterativeSolverStrategy() = default;
        virtual void estimateOpticalFlow(
            opticalflow::Motion& motion,
            const opticalflow::Image& Iref,
            const opticalflow::Image& Imov
        ) = 0;

        const solverParameters& parameters() const {
            return _solverParameters;
        }
};

// Concrete implementations of the iterative solver interface
class HornSchunckStrategy : public IterativeSolverStrategy {
    private:
        dim dimin;

        std::unique_ptr<opticalflow::Motion> _motionAverage;
        std::unique_ptr<opticalflow::Motion> _imageGradient;
        std::unique_ptr<opticalflow::Image> _imageDifference;

        // Remove the default constructor
        HornSchunckStrategy() = delete;

    public:
        HornSchunckStrategy(const solverParameters& parameters) : dimin(parameters.getDimensions()), IterativeSolverStrategy(parameters) {
            _motionAverage = std::make_unique<opticalflow::Motion>(dimin);
            _imageGradient = std::make_unique<opticalflow::Motion>(dimin);
            _imageDifference = std::make_unique<opticalflow::Image>(dimin);
        }
        ~HornSchunckStrategy() = default;

        void estimateOpticalFlow(opticalflow::Motion& motion, const opticalflow::Image& Iref, const opticalflow::Image& Imov) override {
            // Registration parameters
            const solverParameters& parameters = _solverParameters;

            // Auxiliary variable
            opticalflow::Motion motionNext(dimin);

            // Create convolution kernels
            const opticalflow::averageConv2d filter(dim(3,3));

            // Dereference some variables
            opticalflow::Motion& motionAverage = *_motionAverage;
            opticalflow::Motion& imageGradient = *_imageGradient;
            opticalflow::Image& imageDifference = *_imageDifference;

            // Calculate spatial and temporal derivative
            opticalflow::gradients::gradient(imageGradient, 0.5*(Iref + Imov)); // Symmetric gradient

            imageDifference = Imov - Iref;
            filter.convolute(imageDifference);

            // Regularization parameters
            double falpha = 4.0 * parameters.getAlpha();

            for (std::size_t iter = 0; iter < _solverParameters.getNumIter(); ++iter) {
                opticalflow::gradients::hornSchunckAverage(motionAverage, motion);

                for (std::size_t idx = 0; idx < _solverParameters.getSize(); ++idx) {
                    // Get values
                    const vector2d& mAvg = motionAverage.at(idx);
                    const vector2d& dI = imageGradient.at(idx);
                    const double& It = imageDifference.at(idx);

                    // Calculate prefactor
                    double s = (dot(mAvg, dI) + It) / (falpha + normsq(dI));

                    // Horn-Schunck iteration
                    motionNext.set(mAvg - s * dI, idx);
                }

                // Convergence criteria
                double du = opticalflow::motion::norm(motion - motionNext);
                double m = opticalflow::motion::norm(motionNext);
                if (du < _solverParameters.getEps() * std::max(1.0, m))
                    break;

                // Swap
                std::swap(motion, motionNext);
            }

        }
};

class CorneliusKanadeStrategy : public IterativeSolverStrategy {
    private:
        dim dimin;

        std::unique_ptr<opticalflow::Motion> _motionAverage;
        std::unique_ptr<opticalflow::Image> _cAverage;
        std::unique_ptr<opticalflow::Motion> _imageGradient;
        std::unique_ptr<opticalflow::Image> _imageDifference;

        // Remove the default constructor
        CorneliusKanadeStrategy() = default;


    public:
        CorneliusKanadeStrategy(const solverParameters& parameters) : dimin(parameters.getDimensions()), IterativeSolverStrategy(parameters) {
            _motionAverage = std::make_unique<opticalflow::Motion>(dimin);
            _cAverage = std::make_unique<opticalflow::Image>(dimin);
            _imageGradient = std::make_unique<opticalflow::Motion>(dimin);
            _imageDifference = std::make_unique<opticalflow::Image>(dimin);
        }
        ~CorneliusKanadeStrategy() = default;

        void estimateOpticalFlow(opticalflow::Motion& motion, const opticalflow::Image& Iref, const opticalflow::Image& Imov) override {
            // Registration parameters
            const solverParameters& parameters = _solverParameters;

            // The residue field
            opticalflow::Image c(dimin);

            // Auxiliary variable
            opticalflow::Motion motionNext(dimin);
            opticalflow::Image cNext(dimin);

            // Create convolution kernels
            const opticalflow::averageConv2d filter(dim(3,3));

            // Dereference some variables
            opticalflow::Motion& motionAverage = *_motionAverage;
            opticalflow::Image& cAverage = *_cAverage;
            opticalflow::Motion& imageGradient = *_imageGradient;
            opticalflow::Image& imageDifference = *_imageDifference;

            // Calculate spatial and temporal derivative
            opticalflow::gradients::gradient(imageGradient, 0.5*(Iref + Imov)); // Symmetric gradient

            imageDifference = Imov - Iref;
            filter.convolute(imageDifference);

            // Regularization parameters
            double falpha = 4.0 * parameters.getAlpha();
            double fbeta = 4.0 * parameters.getBeta();

            for (std::size_t iter = 0; iter < parameters.getNumIter(); ++iter) {
                opticalflow::gradients::hornSchunckAverage(motionAverage, motion);
                opticalflow::gradients::hornSchunckAverage(cAverage, c);

                for (std::size_t idx = 0; idx < parameters.getSize(); ++idx) {
                    // Get values
                    const vector2d& mAvg = motionAverage.at(idx);
                    const double& cAvg = cAverage.at(idx);
                    const vector2d& dI = imageGradient.at(idx);
                    const double& It = imageDifference.at(idx);

                    // Calculate prefactor
                    double s = (dot(mAvg, dI) + It - cAvg) / (1.0 + normsq(dI)/falpha + 1.0/fbeta);

                    // Cornelius-Kanade iteration
                    motionNext.set(mAvg - s * dI / falpha, idx);
                    cNext.set(cAvg + s / fbeta, idx);
                }

                // Convergence criteria
                double du = opticalflow::motion::norm(motion - motionNext);
                double m = opticalflow::motion::norm(motionNext);
                if (du < _solverParameters.getEps() * std::max(1.0, m))
                    break;

                // Swap
                std::swap(motion, motionNext);
                std::swap(c, cNext);
            }
        }
};

// The context
class IterativeSolver {
    private:
        std::unique_ptr<IterativeSolverStrategy> _strategy;

    public:
        // Constructors and deconstructors
        explicit IterativeSolver(std::unique_ptr<IterativeSolverStrategy> strategy) : _strategy(std::move(strategy)) {};
        ~IterativeSolver() = default;

        // Getters and setters
        const solverParameters& parameters() const {
            return _strategy->parameters();
        }

        // Estimate the optical flow
        void estimateOpticalFlow(
            opticalflow::Motion& motion, 
            const opticalflow::Image& Iref, 
            const opticalflow::Image& Imov) {
            _strategy->estimateOpticalFlow(motion, Iref, Imov);
        }        
};

#endif