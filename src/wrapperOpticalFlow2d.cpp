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
        registrationConfiguration config = mxParseRegistrationConfiguration(prhs[0]);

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
        mxParseOutputField parserMotion(plhs[0]);
        mxParseOutputField parserResidue(plhs[1]);

        myImageRegistration.getEstimatedMotion(parserMotion, dimin);
        myImageRegistration.getResidueImage(parserResidue, dimin);
    }

    // Warp the input image with the estimated motion
    else if((nlhs == 1) && (nrhs == 1) && (ImageRegistration::isInitialized())) {
        ImageRegistration& myImageRegistration = ImageRegistration::getInstance();

        mxParseInputField parserMovImage(prhs[0]);
        mxParseOutputField parserRegImage(plhs[0]);

        myImageRegistration.warp2d(parserRegImage, parserMovImage, dimin);
    }

    else {
        mexErrMsgTxt("Error: invalid number of input and output variables gives.\n");
    }

    // Done
    return;
}