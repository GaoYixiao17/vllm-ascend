#ifndef FA_L1_TENSOR_H
#define FA_L1_TENSOR_H

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif

using AscendC::LocalTensor;

enum class L1Format {
    NZ = 0
};

enum class ScaleTrans {
    NO_TRANS = 0,
    ND2NZ = 1,
    DN2NZ = 2
};

template <typename Q_T, L1Format FORMAT>
struct FaL1Tensor {
    LocalTensor<Q_T> tensor;
    uint32_t rowCount;
};

#endif
