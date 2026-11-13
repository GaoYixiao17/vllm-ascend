#pragma once
#include <hccp_ctx.h>
void verify_transport(void* ctx, void*& qp, const QpCreateInfo& local,
                      const CqInfoT& cq, const QpCreateAttr& qp_attrs, void* token_handle, const char* binary,
                      const char* endpoint_file, const char* server, unsigned port, unsigned seed_offset, unsigned batch_window=0, unsigned repeats=30, unsigned lanes=1);
