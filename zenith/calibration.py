from dataclasses import dataclass
import numpy as np


@dataclass
class Calibrator:
    radii: list
    nominal_coverage: float
    sample_count: int
    fallback: str | None

    @classmethod
    def fit(cls, actual, predicted, coverage=.90, min_count=30):
        errors = np.abs(np.asarray(actual, float) - np.asarray(predicted, float))
        if errors.ndim != 2 or errors.shape[1] != 8 or len(errors) == 0 or not np.isfinite(errors).all():
            raise ValueError("Calibration requires finite held-out eight-week residuals")
        fallback = "pooled absolute weekly residuals: sparse calibration launches" if len(errors) < min_count else None
        def radius(values):
            # Finite-sample rank, capped to n for tiny samples; coverage is empirical, not guaranteed.
            rank = min(len(values), int(np.ceil((len(values) + 1) * coverage)))
            return float(np.sort(values)[rank - 1])
        radii = [radius(errors.ravel())] * 8 if fallback else [radius(errors[:, w]) for w in range(8)]
        return cls(radii, coverage, len(errors), fallback)

    def bounds(self, point):
        point = np.asarray(point, float)
        return np.maximum(0, point - self.radii), point + self.radii

    def to_dict(self):
        return {"radii": self.radii, "nominal_coverage": self.nominal_coverage, "sample_count": self.sample_count,
                "fallback": self.fallback, "method": "symmetric held-out absolute residual quantile by launch week",
                "interpretation": "Marginal weekly bands, not a joint eight-week interval"}
