import numpy as np

def kernel_matrix(kernel: dict) -> np.ndarray:
    values = np.array([float(value) for value in kernel["k"].split()], dtype=np.float32)
    return np.flip(values.reshape(kernel["kernel_h"], kernel["patch_w"]))

def split_existing_spec(spec: dict) -> dict:
    """Algebraically partition each globally-normalized 28x9 correlation."""
    result = {key: value for key, value in spec.items() if key != "blocks"}
    result["split_w"] = 7
    result["blocks"] = []
    for block in spec["blocks"]:
        matrix = kernel_matrix(block)
        strips = []
        partial_bounds = []
        for strip_x in range(0, block["patch_w"], 7):
            strip = matrix[:, strip_x:strip_x + 7]
            positive = float(strip[strip > 0].sum()) / float(block["max"])
            negative = float(-strip[strip < 0].sum()) / float(block["max"])
            partial_bounds.append(max(positive, negative))
        # q/(2R)+.5 maps every possible partial response q into [0,1].
        range_bound = max(partial_bounds) * 1.0001
        for strip_x in range(0, block["patch_w"], 7):
            strip = matrix[:, strip_x:strip_x + 7]
            strips.append({
                "k": " ".join(f"{value:.3f}" for value in np.flip(strip).flatten()),
                "max": float(block["max"]) * 2.0 * range_bound, "bias": 0.5,
                "dx": int(block["dx"] + strip_x), "patch_w": 7,
                "kernel_h": block["kernel_h"], "strip_x": strip_x})
        result["blocks"].append({"dx": block["dx"], "patch_w": block["patch_w"],
                                 "kernel_h": block["kernel_h"], "combine": "mean",
                                 "encoding_range_bound": range_bound,
                                 "reconstruct_scale": 8.0 * range_bound,
                                 "reconstruct_offset": -4.0 * range_bound,
                                 "strips": strips})
    result["n_convolutions"] = sum(len(block["strips"]) for block in result["blocks"])
    return result
