#ifndef GRADIENTS_HPP
#define GRADIENTS_HPP

#include "coord2d.hpp"
#include "Field.hpp"

namespace opticalflow {
    namespace gradients {
        // First order partial derivatives
        template <typename T>
        inline T dx(const opticalflow::Field<T>& field, const std::size_t i, const std::size_t j) {
            const dim dimin = field.getDimensions();
            if (dimin.x < 2)
                throw std::runtime_error("In T gradients::dx(const Field<T>&, const std::size_t, const std::size_t), x-dimension must be at least 2.");

            if (i == 0)
                return field.at(i+1,j) - field.at(i,j); 
            else if (i == dimin.x-1)
                return field.at(i,j) - field.at(i-1, j);
            else
                return (field.at(i+1,j) - field.at(i-1,j)) / 2.0; 
        }

        template <typename T>
        inline T dy(const opticalflow::Field<T>& field, const std::size_t i, const std::size_t j) {
            const dim dimin = field.getDimensions();
            if (dimin.y < 2)
                throw std::runtime_error("In T gradients::dy(const Field<T>&, const std::size_t, const std::size_t), y-dimension must be at least 2.");

            if (j == 0)
                return field.at(i,j+1) - field.at(i,j); 
            else if (j == dimin.y-1)
                return field.at(i,j) - field.at(i, j-1);
            else
                return (field.at(i,j+1) - field.at(i,j-1)) / 2.0; 
        }

        template <typename T>
        inline void hornSchunckAverage(opticalflow::Field<T>& fieldAverage, const opticalflow::Field<T>& field) {
            // Check that input dimensions are OK
            if (fieldAverage.getDimensions() != field.getDimensions())
                throw std::runtime_error("Error in gradients::hornSchunckAverage(opticalflow::Field<T>&, const opticalflow::Field<T>&): input dimensions have to be the same as target");

            // Get the dimensions of the image
            const dim dimin = field.getDimensions();

            // Iterate over interior points
            for (std::size_t i = 1; i < dimin.x-1; ++i) {
                for (std::size_t j = 1; j < dimin.y-1; ++j)
                    fieldAverage.set(0.25 * (field.at(i+1,j) + field.at(i-1,j) + field.at(i,j+1) + field.at(i,j-1)), i, j);
            }

            // Iterate over edges
            for (std::size_t j = 1; j < dimin.y-1; ++j) {
                fieldAverage.set(0.25 * (field.at(1,j) + field.at(0,j) + field.at(0,j+1) + field.at(0,j-1)), 0, j);
                fieldAverage.set(0.25 * (field.at(dimin.x-2, j) + field.at(dimin.x-1, j) + field.at(dimin.x-1, j+1) + field.at(dimin.x-1, j-1)), dimin.x-1, j);
            }

            for (std::size_t i = 1; i < dimin.x-1; ++i) {
                fieldAverage.set(0.25 * (field.at(i,1) + field.at(i,0) + field.at(i+1,0) + field.at(i-1,0)), i, 0);
                fieldAverage.set(0.25 * (field.at(i,dimin.y-2) + field.at(i,dimin.y-1) + field.at(i+1,dimin.y-1) + field.at(i-1,dimin.y-1)), i, dimin.y-1);
            }

            // Corner points
            fieldAverage.set(0.25 * (field.at(1,0) + field.at(0,0) + field.at(0,1) + field.at(0,0)), 0, 0);
            fieldAverage.set(0.25 * (field.at(dimin.x-2,0) + field.at(dimin.x-1,0) + field.at(dimin.x-1,1) + field.at(dimin.x-1,0)), dimin.x-1, 0);
            fieldAverage.set(0.25 * (field.at(0,dimin.y-2) + field.at(0,dimin.y-1) + field.at(1,dimin.y-1) + field.at(0,dimin.y-1)), 0, dimin.y-1);
            fieldAverage.set(0.25 * (field.at(dimin.x-2,dimin.y-1) + field.at(dimin.x-1,dimin.y-1) + field.at(dimin.x-1,dimin.y-2) + field.at(dimin.x-1, dimin.y-1)),dimin.x-1,dimin.y-1);
        }
        
        inline void gradient(opticalflow::Motion& dI, const opticalflow::Image& image) {
            // Check that input dimensions are OK
            if (image.getDimensions() != dI.getDimensions())
                throw std::runtime_error("Error in gradients::gradient(opticalflow::Motion&, const opticalflow::Image&, const opticalflow::Image&): input dimensions have to be the same as target");

            // Get the dimensions of the image
            const dim dimin = image.getDimensions();

            for (std::size_t i = 0; i < dimin.x; i++) {
                for (std::size_t j = 0; j < dimin.y; j++)
                    dI.set(vector2d(gradients::dx(image, i, j), gradients::dy(image, i, j)), i, j);
            }
        }

        inline void jacobian(opticalflow::Image& image, const opticalflow::Motion& motion) {
            // Check that input dimensions are OK
            if (image.getDimensions() != motion.getDimensions())
                throw std::runtime_error("Error in gradients::jacobian(Image&, const opticalflow::Motion&): input dimensions have to be the same as target");

            // Get the dimensions of the image
            const dim dimin = image.getDimensions();

            // Store the input in the object
            vector2d dudx, dudy;
            for (std::size_t i = 0; i < dimin.x; i++) {
                for (std::size_t j = 0; j < dimin.y; j++) {
                    dudx = gradients::dx<vector2d>(motion, i, j);
                    dudy = gradients::dy<vector2d>(motion, i, j);

                    image.set((1.0 + dudx.x) * (1.0 + dudy.y) - dudx.y * dudy.x, i, j);
                }
            }
            // Done
            return;
        }
    }
}

#endif