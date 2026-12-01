#include <cstring>
#include <stdexcept>
#include <mex.h>

#include "coord2d.hpp"
#include "Field.hpp"
#include "ImageRegistration.h"
#include "interp2d.hpp"
#include "mxParseRegistrationConfiguration.hpp"
#include "mxParseField.hpp"

#include <memory>

static dim dimin;

void mexFunction (int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    mexAtExit(ImageRegistration::shutdownInstance);

    // Set registration parameters
    if ((nlhs == 0) && (nrhs == 1)) {
        if (ImageRegistration::isInitialized())
            ImageRegistration::shutdownInstance();

        // Read the registration configuration from the input mxArray
        RegistrationConfiguration config = mxParseRegistrationConfiguration(prhs[0]);

        // Create the ImageRegistration instance with the parsed configuration
        ImageRegistration::createInstance(config);

        // Set the output dimension for image and motion field
        dimin = config.size_image();
    }

    // Load the images and estimate motion through image registration
    else if ((nlhs == 0) && (nrhs == 2) && (ImageRegistration::isInitialized())) {
        // Read the input images
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();

        mxParseInputField parser_ref_image(prhs[0]);
        mxParseInputField parser_mov_image(prhs[1]);

        myImageRegistration.set_reference_image(parser_ref_image, dimin);
        myImageRegistration.set_moving_image(parser_mov_image, dimin);

        // Do the registration
        myImageRegistration.estimate_optical_flow();
    }

    // Return the motion field
    else if ((nlhs == 1) && (nrhs == 0) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();
        mxParseOutputField parser(plhs[0]);

        myImageRegistration.get_estimated_motion(parser, dimin);
    }

    // Return the motion field and residue image
    else if ((nlhs == 2) && (nrhs == 0) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();
        mxParseOutputField parser_motion(plhs[0]);
        mxParseOutputField parser_residue(plhs[1]);

        myImageRegistration.get_estimated_motion(parser_motion, dimin);
        myImageRegistration.get_residue_image(parser_residue, dimin);


        // myImageRegistration.get_estimated_motion(
        //     std::make_unique<mxParseField>(plhs[0]),
        //     dimin
        // );

        // myImageRegistration.get_residue_image(
        //     std::make_unique<mxParseField>(plhs[1]),
        //     dimin
        // );
    }

    // Warp the input image with the estimated motion
    else if((nlhs == 1) && (nrhs == 1) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();

        mxParseInputField in_parser(prhs[0]);
        opticalflow::Image Imov = in_parser.readImage(dimin);

        // Warp the image with the motion field
        opticalflow::Image Ireg(dimin);
        const opticalflow::Motion& motion = myImageRegistration.get_estimated_motion();
        opticalflow::interp2d::warp2d(Ireg, Imov, motion);

        // Create output array and poiter to data
        mxParseOutputField out_parser(plhs[0]);
        out_parser.writeImage(Ireg, dimin);
    }

    // Close the library
    // else if ((nlhs == 0) && (nrhs == 0) && (ImageRegistration::isInitialized())) {
    //     ImageRegistration::shutdownInstance();
    // }

    else {
        mexErrMsgTxt("Error: invalid number of input and output variables gives.\n");
    }

    // Done
    return;
}