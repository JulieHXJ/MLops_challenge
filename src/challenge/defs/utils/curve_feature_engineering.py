"""Curve feature engineering module."""

import numpy as np
import pandas as pd

from challenge.defs.utils.config import SEQUENCE_COLUMNS


class CurveFeatureExtractor:
    """Feature extractor for f017 and f090 curve columns."""

    def __init__(self):
        """Initialize curve feature extractor."""
        pass

    @staticmethod
    def parse_curve(s):
        """Convert string curve: 'x1,y1;x2,y2;...' into numpy arrays x, y."""
        pts = [p.split(",") for p in str(s).split(";")]
        x = np.array([float(p[0]) for p in pts])
        y = np.array([float(p[1]) for p in pts])
        return x, y

    @staticmethod
    def compute_common_features(x, y):
        """Features valid for ANY curve."""
        mean_y = np.mean(y)
        std_y = np.std(y)
        max_y = np.max(y)
        min_y = np.min(y)

        auc = np.trapezoid(y, x)

        slope = np.polyfit(x, y, 1)[0] if len(x) > 1 else np.nan

        return {
            "mean_y": mean_y,
            "std_y": std_y,
            "max_y": max_y,
            "min_y": min_y,
            "auc": auc,
            "slope": slope,
        }

    def compute_f090_features(self, x, y):
        """
        Smooth monotonic curve family
        Focus: trend + knee location + transition region
        """

        feats = self.compute_common_features(x, y)

        # --- knee location (approx via curvature) ---
        if len(x) > 2:
            dy = np.gradient(y, x)
            ddy = np.gradient(dy, x)

            abs_ddy = np.abs(ddy)

            knee_idx = np.argmax(abs_ddy)
            knee_location = x[knee_idx]

            # Transition region = where curvature is significant
            threshold = 0.2 * np.max(abs_ddy)
            active = np.where(abs_ddy >= threshold)[0]

            if len(active) > 0:
                transition_start_temp = x[active[0]]
                transition_end_temp = x[active[-1]]

                # Midpoint of transition region
                transition_temp = (
                                          transition_start_temp + transition_end_temp
                                  ) / 2.0
            else:
                transition_start_temp = np.nan
                transition_temp = np.nan
                transition_end_temp = np.nan

        else:
            knee_location = np.nan
            transition_start_temp = np.nan
            transition_temp = np.nan
            transition_end_temp = np.nan

        feats.update({
            "knee_location": knee_location,
            "transition_start_temp": transition_start_temp,
            "transition_temp": transition_temp,
            "transition_end_temp": transition_end_temp,
        })

        return feats

    def compute_f017_features(self, x, y):
        """Highly non-linear, multi-regime curves.

        Focus: variability + peaks + amplitude shifts.
        """
        feats = self.compute_common_features(x, y)

        peak_idx = np.argmax(y)
        peak_x = x[peak_idx]

        feats.update(
            {
                "peak_x": peak_x,
                "max_y": np.max(y),
                "min_y": np.min(y),
                "std_y": np.std(y),
            }
        )

        return feats

    # ----------------------------
    # MAIN PIPELINE
    # ----------------------------
    def transform(self, df):
        """Add all curve features to dataframe."""
        f017_features = []
        f090_features = []

        for _, row in df.iterrows():
            x17, y17 = self.parse_curve(row["f017"])
            x90, y90 = self.parse_curve(row["f090"])

            f017_features.append(self.compute_f017_features(x17, y17))
            f090_features.append(self.compute_f090_features(x90, y90))

        f017_df = pd.DataFrame(f017_features).add_prefix("f017_")
        f090_df = pd.DataFrame(f090_features).add_prefix("f090_")


        return pd.concat([df.reset_index(drop=True), f017_df, f090_df], axis=1)
