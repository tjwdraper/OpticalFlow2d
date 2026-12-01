#ifndef MX_PARSE_FIELD_HPP
#define MX_PARSE_FIELD_HPP

#include "parseField.hpp"

#include <mex.h>

// mx concrete implementation
class mxParseInputField : public parseInputField {
    private:
        const mxArray* _field;

    public:
        mxParseInputField(const mxArray* field) : _field(field) {}
        ~mxParseInputField() = default;

        virtual opticalflow::Image readImage(const dim dimin) const override {
            // Check if _field is valid mxArray pointer to read from
            if (mxGetNumberOfDimensions(_field) != 2)
                mexErrMsgIdAndTxt("mxParseInputField:InputError", "_field variable is a matrix with more than two dimensions!");

            const mwSize* dims = mxGetDimensions(_field);
            if (dims[0] != dimin.x || dims[1] != dimin.y)
                mexErrMsgIdAndTxt("mxParseInputField:InputError", "_field array dimensions do not meet input dimensions.");

            // Get a pointer to the data
            double* data = mxGetPr(_field);

            // Allocate output object
            opticalflow::Image image(dimin);

            // Copy data
            std::copy(data, data + image.get_size(), image.data());

            // Done
            return image;
        }
        virtual opticalflow::Motion readMotion(const dim dimin) const override {
            // Check if _field is valid mxArray pointer to read from
            if (mxGetNumberOfDimensions(_field) != 3)
                mexErrMsgIdAndTxt("mxParseField:InputError", "_field variable is a matrix with more than two dimensions!");

            const mwSize* dims = mxGetDimensions(_field);
            if (dims[0] != dimin.x || dims[1] != dimin.y || dims[2] != 2)
                mexErrMsgIdAndTxt("mxParseField:InputError", "_field array dimensions do not meet input dimensions.");

            // Get a pointer to the data
            double* data = mxGetPr(_field);

            // Allocate output object
            opticalflow::Motion motion(dimin);
            vector2d* vals = motion.data();

            // Copy data
            const int N = motion.get_size();
            for (int i = 0; i < N; ++i) {
                vals[i].x = data[i];
                vals[i].y = data[i + N];
            }

            // Done
            return motion;  
        } 
};

class mxParseOutputField : public parseOutputField {
    private:
        mxArray*& _field;

    public:
        mxParseOutputField(mxArray*& field) : _field(field) {}
        ~mxParseOutputField() = default;

        virtual void writeImage(const opticalflow::Image& image, const dim dimin) override {
            if (_field != nullptr)
                mexErrMsgIdAndTxt("mxParseField::AllocationError", "Output array is already initialized!");

            const mwSize dimin_mw[2] = {dimin.x, dimin.y};
            _field = mxCreateNumericArray(2, dimin_mw, mxDOUBLE_CLASS, mxREAL);
            double* data = mxGetPr(_field);

            std::copy(image.begin(), image.end(), data);
        }
        virtual void writeMotion(const opticalflow::Motion& motion, const dim dimin) override {
            if (_field != nullptr)
                mexErrMsgIdAndTxt("mxParseField::AllocationError", "Output array is already initialized!");
            
            const mwSize dimin_mw[3] = {dimin.x, dimin.y, 2};
            _field = mxCreateNumericArray(3, dimin_mw, mxDOUBLE_CLASS, mxREAL);
            double* data = mxGetPr(_field);

            const std::size_t N = motion.get_size();

            for (int i = 0; i < N; ++i) {
                const vector2d v = motion.at(i);
                data[i + 0*N] = v.x;
                data[i + 1*N] = v.y;
            }
        }
};


#endif