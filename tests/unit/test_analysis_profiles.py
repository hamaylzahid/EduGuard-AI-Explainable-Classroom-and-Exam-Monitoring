from backend.config.settings import ANALYSIS_PROFILE_PRESETS


def test_profiles_have_monotonic_compute_cost():
    fast = ANALYSIS_PROFILE_PRESETS["fast_cpu"]
    balanced = ANALYSIS_PROFILE_PRESETS["balanced_cpu"]
    high = ANALYSIS_PROFILE_PRESETS["high_accuracy"]
    assert fast["inference_max_dimension"] < balanced["inference_max_dimension"] <= high["inference_max_dimension"]
    assert fast["pose_interval"] > balanced["pose_interval"] > high["pose_interval"]
    assert fast["object_detection_interval"] > balanced["object_detection_interval"] > high["object_detection_interval"]
