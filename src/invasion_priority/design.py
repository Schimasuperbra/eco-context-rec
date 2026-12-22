"""Retained ecological model families."""
FEATURE_SETS = {"fr": ["local_fit", "nearest_resident_similarity"]}
LINEAR_FAMILIES = ("direction",)
NONLINEAR_FAMILIES = ("interaction", "spline", "hist")
NEW_FEATURES = {
    "fr_linear": FEATURE_SETS["fr"],
    "fr_nonlinear": FEATURE_SETS["fr"],
    "f_nonlinear": ["local_fit"],
    "r_nonlinear": ["nearest_resident_similarity"],
}
FIXED_METHODS = ("local_fit", "negative_resident", "subtract")
CORE_LEARNED = ("fr_linear", "fr_nonlinear", "f_nonlinear", "r_nonlinear")


def families_for(variant, requested):
    if variant.endswith("_linear"):
        if not set(requested) & {"direction", "linear", "elastic"}:
            raise ValueError(
                f"{variant} needs the direction (or legacy linear/elastic alias) family."
            )
        return ("direction",)
    allowed = (
        LINEAR_FAMILIES
        if variant.endswith("_linear")
        else NONLINEAR_FAMILIES
        if variant.endswith("_nonlinear")
        else tuple(requested)
    )
    chosen = tuple((f for f in requested if f in allowed))
    if not chosen:
        raise ValueError(
            f"{variant} has no compatible model families: requested {list(requested)}; allowed {list(allowed)}. Linear and nonlinear arms cannot substitute for one another."
        )
    return chosen
