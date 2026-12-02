////////////////////////////////////////////////////////////////////////////////////////////////////
// This file defines two structures:
// 1. solverParameters: contains the parameters for the IterativeSolver class, which are used to 
//      estimate the optical flow at any given resolution scale.
// 2. registrationConfiguration: contains the parameters for the ImageRegistration class, which
//      are used to configure the multiscale image registration process.
///////////////////////////////////////////////////////////////////////////////////////////////////

#ifndef REGISTRATION_CONFIGURATION_HPP
#define REGISTRATION_CONFIGURATION_HPP

#include <string>
#include <map>
#include <vector>

#include "coord2d.hpp"
#include "mxParser.hpp"

enum class verboseOption {SILENT, DISABLE_WARNING, VERBOSE};
enum class modelOption {HORN_SCHUNCK, CORNELIUS_KANADE};

inline const std::map<std::string, verboseOption> mapperVerboseOption {
    {"silent", verboseOption::SILENT},
    {"disable-warnings", verboseOption::DISABLE_WARNING},
    {"verbose", verboseOption::VERBOSE}
};

inline const std::map<std::string, modelOption> mapperModelOption {
    {"horn-schunck", modelOption::HORN_SCHUNCK},
    {"cornelius-kanade", modelOption::CORNELIUS_KANADE}
};

struct solverParameters {
    dim _dimin; 
    dim _stride;
    std::size_t _size;

    double _alpha;
    double _beta;
    double _eps;
    std::size_t _niter;

    dim getDimensions() const {
        return _dimin;
    }

    std::size_t getSize() const {
        return _size;
    }

    double getAlpha() const {
        return _alpha;
    }

    double getBeta() const {
        return _beta;
    }

    double getEps() const {
        return _eps;
    }

    std::size_t getNumIter() const {
        return _niter;
    }
};

struct registrationConfiguration {
    verboseOption _verboseOption;
    modelOption _modelOption;

    std::size_t _nscales;
    std::size_t _nrefine;
    std::vector<solverParameters> _solverParameters;

    double resampling_factor;

    verboseOption getVerboseOption() const {
        return _verboseOption;
    }

    modelOption getModelOption() const {
        return _modelOption;
    }

    std::size_t getNumScales() const {
        return _nscales;
    }

    std::size_t getNumRefine() const {
        return _nrefine;
    }

    solverParameters getSolverParameters(const int s) const {
        return _solverParameters[s];
    }

    dim getImageSize() {
        if (_solverParameters.empty())
            throw std::logic_error("Error: std::vector<solverParameters> is empty.");
        return _solverParameters[0].getDimensions();
    }
};

#endif