#ifndef INTERP_2D_HPP
#define INTERP_2D_HPP

#include "Field.hpp"

#include <cmath>
#include <stdexcept>

namespace opticalflow {
    namespace interp2d {
        // Template for interpolation
        template <typename T>
        T clampAtBoundary(const opticalflow::Field<T>& field, long posx, long posy, const dim dimin) {
            if (posx < 0) {posx = 0;}
            if (posy < 0) {posy = 0;}
            if (posx > dimin.x-1) {posx = dimin.x-1;}
            if (posy > dimin.y-1) {posy = dimin.y-1;}
            return field.at(posx, posy);
        }

        template <typename T>
        T interpolateAtValue(const opticalflow::Field<T>& field, const vector2d pos, const dim dimin) {
            const double px = pos.x; const long dx = static_cast<long>(std::floor(px)); const double fx = px - static_cast<double>(dx);
            const double py = pos.y; const long dy = static_cast<long>(std::floor(py)); const double fy = py - static_cast<double>(dy);

            T val{};

            val += clampAtBoundary(field, dx, dy, dimin)*(1.0-fx)*(1.0-fy);
            val += clampAtBoundary(field, dx+1, dy, dimin)*fx*(1.0-fy);
            val += clampAtBoundary(field, dx, dy+1, dimin)*(1.0-fx)*fy;
            val += clampAtBoundary(field, dx+1, dy+1, dimin)*fx*fy;

            return val;
        }

        template <typename T>
        void interp2d(opticalflow::Field<T>& fieldOutput, const opticalflow::Field<T>& fieldInput, const opticalflow::Motion& motion) {
            const dim dimOutput = fieldOutput.getDimensions();
            const dim dimInput = fieldInput.getDimensions();

            for (std::size_t i = 0; i < dimOutput.x; ++i) {
                for (std::size_t j = 0; j < dimOutput.y; ++j) {
                    const vector2d p = vector2d(static_cast<double>(i), static_cast<double>(j)) + motion.at(i,j);

                    T val = interpolateAtValue<T>(fieldInput, p, dimInput);

                    fieldOutput.set(val, i, j);
                }
            }
        }


        // Warp image with deformation vector field
        inline void warp2d(opticalflow::Image& imageOutput, const opticalflow::Image& imageInput, const opticalflow::Motion& motion) {
            interp2d::interp2d<double>(imageOutput, imageInput, motion);
        }

        // Accumulate deformation vector fields, i.e. calculate the result of 1 + u_acc <- (1 + u) \circ (1 + uInputterp)
        inline void accumulate(opticalflow::Motion& motion_acc, const opticalflow::Motion& motion, const opticalflow::Motion& motionInterpolation) {
            interp2d::interp2d<vector2d>(motion_acc, motion, motionInterpolation);
            motion_acc += motionInterpolation;
        }
        inline void accumulate(opticalflow::Motion& motion, const opticalflow::Motion& motionInterpolation) {
            opticalflow::Motion motionTmp(motion.getDimensions());
            interp2d::accumulate(motionTmp, motion, motionInterpolation);
            motion = std::move(motionTmp);
        }

        // Resize
        inline void resize(opticalflow::Image& imageOutput, const opticalflow::Image& imageInput) {
            const dim dimOutput = imageOutput.getDimensions();
            const dim dimInput = imageInput.getDimensions();

            const vector2d factor(
                static_cast<double>(dimInput.x) / static_cast<double>(dimOutput.x),
                static_cast<double>(dimInput.y) / static_cast<double>(dimOutput.y)
            );

            for (std::size_t i = 0; i < dimOutput.x; ++i) {
                for (std::size_t j = 0; j < dimOutput.y; ++j) {
                    vector2d pos(
                        (static_cast<double>(i) + 0.5) * factor.x - 0.5,
                        (static_cast<double>(j) + 0.5) * factor.y - 0.5
                    );

                    imageOutput.set(
                        interpolateAtValue<double>(imageInput, pos, dimInput),
                        i, j
                    );
                }
            }
        }
        inline void resize(opticalflow::Motion& motionOutput, const opticalflow::Motion& motionInput) {
            const dim dimOutput = motionOutput.getDimensions();
            const dim dimInput = motionInput.getDimensions();

            const vector2d factor(
                static_cast<double>(dimInput.x) / static_cast<double>(dimOutput.x),
                static_cast<double>(dimInput.y) / static_cast<double>(dimOutput.y)
            );

            for (std::size_t i = 0; i < dimOutput.x; ++i) {
                for (std::size_t j = 0; j < dimOutput.y; ++j) {
                    vector2d pos(
                        (static_cast<double>(i) + 0.5) * factor.x - 0.5,
                        (static_cast<double>(j) + 0.5) * factor.y - 0.5
                    );

                    vector2d val = interpolateAtValue<vector2d>(motionInput, pos, dimInput);

                    motionOutput.set(vector2d(val.x / factor.x, val.y / factor.y), i, j);
                }
            }
        }
    }
}

#endif