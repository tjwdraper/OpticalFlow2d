#ifndef PARSE_FIELD_HPP
#define PARSE_FIELD_HPP

#include "coord2d.hpp"
#include "Field.hpp"

class parseInputField {
    public:
        virtual opticalflow::Image readImage(const dim dimin) const = 0;
        virtual opticalflow::Motion readMotion(const dim dimin) const = 0;
        virtual ~parseInputField() = default;
};

class parseOutputField {
    public:
        virtual void writeImage(const opticalflow::Image& image, const dim dimin) = 0;
        virtual void writeMotion(const opticalflow::Motion& motion, const dim dimin) = 0;
        virtual ~parseOutputField() = default;
};

#endif