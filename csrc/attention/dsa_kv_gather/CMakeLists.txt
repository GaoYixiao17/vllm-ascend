# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

# The dsa_kv_gather operator (aclnnDsaKvGather, aclnnGetPutBatch, aclnnSendWait)
# is built and installed from the NIDS repository as a vendor OPP package
# (ASCEND_CUSTOM_OPP_PATH). This directory's op_host/ and op_kernel/ sources are
# kept for reference but NOT compiled here. The torch adapter header
# (dsa_kv_gather_torch_adpt.h) is still included by torch_binding.cpp to
# register the torch.ops._C_ascend.dsa_kv_gather binding, which calls the
# pre-installed aclnn operators via EXEC_NPU_CMD.
#
# To re-enable local compilation (e.g. for standalone testing), uncomment:
# add_subdirectory(op_host)
