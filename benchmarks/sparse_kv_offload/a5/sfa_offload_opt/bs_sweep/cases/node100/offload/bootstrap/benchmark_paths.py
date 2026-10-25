from pathlib import Path

RUN = Path("/tmp/dp16-validation-20261025/replay-sfa-opt-matched-hot-dp16-20261026")
INPUT = Path("/previous/mxfp4-offload/input")
SNAPSHOT = Path("/previous/mxfp4-offload/capture/rank0")
BINDING_DIR = Path("/workspace/pr24-review-20261024/kvio-native-merge-20261025/binding")
CACHE_MODE = "offload"
OPP_PATHS = (
    "/workspace/pr24-review-20261024/kvio-native-merge-20261025/opp/vendors/custom_transformer",
    "/workspace/pr24-review-20261024/full-base-opp/vendors/custom_transformer",
)
SFA_OPT_BINDING = Path("/tmp/dp16-validation-20261025/sfa_opt_binding.so")
OPP_PATHS = (
    "/tmp/dp16-validation-20261025/sfa-opt-opp-nosplit-v2/vendors/custom_transformer",
    "/workspace/pr24-review-20261024/kvio-native-merge-20261025/opp/vendors/custom_transformer",
    "/workspace/pr24-review-20261024/full-base-opp/vendors/custom_transformer",
)
