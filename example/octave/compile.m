clc;
clear all;
close all;

% Static library can be created building from CMakeLists.txt in root project folder. If not, the 
% MEX function can be compiled from scratch.
compileOption = 'linkToStaticLibrary'; 

% Check if script is running from GNU Octave
isOctave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if ~isOctave
    error("Script is not run from Octave (using Matlab?)");
end

% Compile MEX function.
if strcmp(compileOption, 'linkToStaticLibrary')
    fprintf("Compiling mex function: link to static ImageRegistration library.\n");
    mkoctfile --mex -I./include -I./include/io -I./include/opticalflow ...
            -L./mex -lImageRegistration ...
            -o ./mex/OctaveOpticalFlow2d.mex ...
            ./src/wrapperOpticalFlow2d.cpp
else
    fprintf("Compiling mex function: compile all source files.\n");
    mkoctfile --mex -I./include -I./include/io -I./include/opticalflow ...
            -o ./mex/OctaveOpticalFlow2d.mex ...
            ./src/ImageRegistration.cpp ...
            ./src/wrapperOpticalFlow2d.cpp
end

