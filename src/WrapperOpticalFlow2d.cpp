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
        dimin = config.getImageSize();
    }

    // Load the images and estimate motion through image registration
    else if ((nlhs == 0) && (nrhs == 2) && (ImageRegistration::isInitialized())) {
        // Read the input images
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();

        mxParseInputField parserRefImage(prhs[0]);
        mxParseInputField parserMovImage(prhs[1]);

        myImageRegistration.setReferenceImage(parserRefImage, dimin);
        myImageRegistration.setMovingImage(parserMovImage, dimin);

        // Do the registration
        myImageRegistration.estimateOpticalFlow();
    }

    // Return the motion field
    else if ((nlhs == 1) && (nrhs == 0) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();
        mxParseOutputField parser(plhs[0]);

        myImageRegistration.getEstimatedMotion(parser, dimin);
    }

    // Return the motion field and residue image
    else if ((nlhs == 2) && (nrhs == 0) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();
        mxParseOutputField parser_motion(plhs[0]);
        mxParseOutputField parser_residue(plhs[1]);

        myImageRegistration.getEstimatedMotion(parser_motion, dimin);
        myImageRegistration.getResidueImage(parser_residue, dimin);
    }

    // Warp the input image with the estimated motion
    else if((nlhs == 1) && (nrhs == 1) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();

        mxParseInputField in_parser(prhs[0]);
        opticalflow::Image Imov = in_parser.readImage(dimin);

        // Warp the image with the motion field
        opticalflow::Image Ireg(dimin);
        const opticalflow::Motion& motion = myImageRegistration.getEstimatedMotion();
        opticalflow::interp2d::warp2d(Ireg, Imov, motion);

        // Create output array and poiter to data
        mxParseOutputField out_parser(plhs[0]);
        out_parser.writeImage(Ireg, dimin);
    }

    else {
        mexErrMsgTxt("Error: invalid number of input and output variables gives.\n");
    }

    // Done
    return;
}