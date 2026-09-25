#ifndef DSA_MAINTAIN_KERNEL_H
#define DSA_MAINTAIN_KERNEL_H

#include "cpu_kernel.h"

namespace aicpu {
class DsaMaintainCpuKernel : public CpuKernel {
public:
    ~DsaMaintainCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;
};

}  // namespace aicpu

#endif  // DSA_MAINTAIN_KERNEL_H
