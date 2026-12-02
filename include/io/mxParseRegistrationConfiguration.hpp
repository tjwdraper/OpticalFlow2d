////////////////////////////////////////////////////////////////////////////////////////////////////
// This file defines a helper function to parse the registration configuration from a Matlab struct
// stored in a mxArray pointer. The function reads the fields of the struct and populates
// a registrationConfiguration object with the corresponding values. It also performs validation
// checks on the parsed values to ensure they are within acceptable ranges.
////////////////////////////////////////////////////////////////////////////////////////////////////

#ifndef MX_PARSE_REGISTRATION_CONFIGURATION_HPP
#define MX_PARSE_REGISTRATION_CONFIGURATION_HPP

#include <vector>
#include <mex.h>

#include "mxParser.hpp"
#include "registrationConfiguration.hpp"

inline registrationConfiguration mxParseRegistrationConfiguration(const mxArray* input) {
    registrationConfiguration config;

    // Parse model and multiscale parameters
    config._verboseOption = mxParser::parseString<verboseOption>(input, "verbose_option", mapperVerboseOption, verboseOption::VERBOSE);
    config._modelOption = mxParser::parseString<modelOption>(input, "optical_flow_option", mapperModelOption, modelOption::HORN_SCHUNCK);
    config._nscales = mxParser::parseArraySize(input, "niter") - 1;
    config._nrefine = mxParser::parseScalar<std::size_t>(input, "nrefine", std::optional<std::size_t>(0));
    
    // Parse the resampling factor
    double resampling_factor = mxParser::parseScalar<double>(input, "resampling_factor", std::optional<double>(0.5));
    if (resampling_factor <= 0.0 || resampling_factor >= 1.0)
        mexErrMsgIdAndTxt("mxParser:ValueError", "resampling_factor must be in the range (0, 1).");
    config.resampling_factor = resampling_factor;

    // Parse registration parameters for each scale
    dim dimin = mxParser::parseDimensions(input, "size_image");

    double alpha = mxParser::parseScalar<double>(input, "alpha", std::optional<double>(0.4));
    if (alpha < 0.0)
        mexErrMsgIdAndTxt("mxParser:ValueError", "alpha has to be positive.");

    double beta = mxParser::parseScalar<double>(input, "beta", std::optional<double>(0.2));
    if (beta < 0.0)
        mexErrMsgIdAndTxt("mxParser:ValueError", "beta has to be positive.");

    double eps = mxParser::parseScalar<double>(input, "eps", std::optional<double>(1e-3));
    
    std::vector<std::size_t> niter(config.getNumScales() + 1);
    int32_T* niter_arr = mxParser::parseArrayPtr<int32_T>(input, "niter");
    for (std::size_t i = 0; i < config.getNumScales() + 1; ++i) {
        if (niter_arr[i] < 0)
            mexErrMsgIdAndTxt("mxParser:ValueError", "field %s contains negative values.", "niter");
        niter[i] = static_cast<std::size_t>(niter_arr[i]);
    }

    // Set registration parameters per level
    config._solverParameters.resize(config.getNumScales() + 1);
    for (int s = static_cast<int>(config.getNumScales()); s >= 0; --s) {
        // Resample the image dimensions for the current scale
        double scale = pow(config.resampling_factor, s);
        const dim dim_s = dim(
            static_cast<std::size_t> (dimin.x * scale),
            static_cast<std::size_t> (dimin.y * scale)
        );

        // Create solverParameters object
        solverParameters solver_params;

        solver_params._dimin = dim_s;
        solver_params._stride = dim(1, dim_s.x);
        solver_params._size = dim_s.x * dim_s.y;
        
        solver_params._alpha = alpha;
        solver_params._beta = beta;
        solver_params._eps = eps;
        solver_params._niter = niter[s];

        // Set the solver parameters for the current scale
        config._solverParameters[s] = solver_params;
    }
    
    // Done
    return config;
}

#endif