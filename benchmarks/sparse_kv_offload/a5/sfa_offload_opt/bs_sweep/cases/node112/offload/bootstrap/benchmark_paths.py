from pathlib import Path

RUN = Path("/experiment/replay-sfa-opt-matched-hot-dp16-20261026")
INPUT = Path("/previous/mxfp4-offload/input")
SNAPSHOT = Path("/previous/mxfp4-offload/snapshot")
BINDING_DIR = Path("/experiment/artifacts/kvio-native-merge-20261025/binding")
CACHE_MODE = "offload"
OPP_PATHS = (
    "/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer",
    "/experiment/artifacts/full-base-opp/vendors/custom_transformer",
)
SFA_OPT_BINDING = Path("/experiment/sfa_opt_binding.so")
OPP_PATHS = (
    "/experiment/sfa-opt-opp-nosplit-v2/vendors/custom_transformer",
    "/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer",
    "/experiment/artifacts/full-base-opp/vendors/custom_transformer",
)
