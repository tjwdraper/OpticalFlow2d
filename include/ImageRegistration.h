#ifndef _IMAGE_REGISTRATION_H_
#define _IMAGE_REGISTRATION_H_

#include "coord2d.hpp"
#include "Field.hpp"
#include "RegistrationConfiguration.hpp"
#include "mxParseField.hpp"
#include "IterativeSolver.hpp"

#include <memory>
#include <vector>

class ImageRegistration {
    private:
        static std::unique_ptr<ImageRegistration> _instance;

        // Remove default constructor, create constructor for registration parameters
        ImageRegistration() = delete;
        ImageRegistration(const RegistrationConfiguration& config);

        // Private members
        std::size_t _nscales;
        std::size_t _nrefine;
        ModelOption _option;
        double _resampling_factor;

        std::vector<std::unique_ptr<IterativeSolver>> _solver;

        std::vector<std::unique_ptr<opticalflow::Image>> _Iref;
        std::vector<std::unique_ptr<opticalflow::Image>> _Imov;
        std::vector<std::unique_ptr<opticalflow::Motion>> _motion;

    public:
        // Instance management
        static void createInstance(const RegistrationConfiguration& config);
        static ImageRegistration& getInstance(); 
        static void shutdownInstance();

        // Deconstructor
        ~ImageRegistration();

        // Check if ImageRegistration has been initialized
        static bool isInitialized(); 

        // Getters and setters
        void setReferenceImage(const parseInputField& parser, const dim dimin);
        void setMovingImage(const parseInputField& parser, const dim dimin);
        
        void getEstimatedMotion(parseOutputField& parser, const dim dimin) const;
        const opticalflow::Motion& getEstimatedMotion() const;

        void getResidueImage(parseOutputField& parser, const dim dimin) const;

        // Estimate motion
        void estimateOpticalFlow();

        // Warp with (estimated) deformation vector field
        void warp2d(parseOutputField& parserImageOut, const parseInputField& parserImageIn, const dim dimin) const;
};

#endif