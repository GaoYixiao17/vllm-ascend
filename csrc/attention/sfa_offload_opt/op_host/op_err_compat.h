#ifndef OP_ERR_COMPAT_H_
#define OP_ERR_COMPAT_H_

#include "error/ops_error.h"
#include "log/ops_log.h"

#ifndef OP_LOGE
#define OP_LOGE(OP_NAME, ...) OPS_LOG_E((OP_NAME), __VA_ARGS__)
#endif

#ifndef OP_LOGI
#define OP_LOGI(OP_NAME, ...) OPS_LOG_I((OP_NAME), __VA_ARGS__)
#endif

#ifndef OP_LOGW
#define OP_LOGW(OP_NAME, ...) OPS_LOG_W((OP_NAME), __VA_ARGS__)
#endif

#ifndef OP_LOGD
#define OP_LOGD(OP_NAME, ...) OPS_LOG_D((OP_NAME), __VA_ARGS__)
#endif

#ifndef OP_CHECK_IF
#define OP_CHECK_IF(COND, LOG_FUNC, EXPR) OPS_ERR_IF((COND), LOG_FUNC, EXPR)
#endif

#endif
