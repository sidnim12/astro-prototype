from dataclasses import asdict, dataclass, field


CATEGORICAL = ("category", "subcategory", "material", "colour", "price_band", "brand_tier")
NUMERIC = ("price", "planned_marketing")
BASE_WEIGHTS = {
    "category": 3.0, "subcategory": 3.0, "material": 1.0, "colour": 0.5,
    "price_band": 1.0, "brand_tier": 1.0, "price": 1.0,
    "planned_marketing": 1.0, "launch_month": 2.0,
}


@dataclass
class ModelConfig:
    k: int = 12
    weights: dict = field(default_factory=lambda: dict(BASE_WEIGHTS))
    nominal_coverage: float = 0.90
    min_calibration: int = 30
    shortage_cost: float = 1.0
    leftover_cost: float = 1.0
    distance_epsilon: float = 1e-9

    def validate(self):
        import math
        if not isinstance(self.k, int) or not isinstance(self.min_calibration, int) or self.k < 1 or not 0 < self.nominal_coverage < 1 or self.min_calibration < 1:
            raise ValueError("Invalid k, coverage, or calibration count")
        if set(self.weights) != set(BASE_WEIGHTS):
            raise ValueError("Weights must name every supported pre-launch feature")
        if any(not math.isfinite(v) or v < 0 for v in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("Feature weights must be finite, nonnegative, and have positive sum")
        if any(not math.isfinite(v) or v < 0 for v in (self.shortage_cost, self.leftover_cost)):
            raise ValueError("Costs must be finite and nonnegative")
        if not math.isfinite(self.distance_epsilon) or self.distance_epsilon <= 0:
            raise ValueError("distance_epsilon must be positive and finite")
        return self

    def to_dict(self):
        return asdict(self)


def tuning_grid(base):
    from dataclasses import replace
    for k in (5, 12, 25):
        for seasonal_weight in (1.0, 3.0):
            yield replace(base, k=k, weights={**base.weights, "launch_month": seasonal_weight})
