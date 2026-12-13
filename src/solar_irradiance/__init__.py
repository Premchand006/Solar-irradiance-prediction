"""Solar irradiance (GHI) prediction from meteorological and air-quality data."""

from solar_irradiance.config import PipelineConfig, SearchConfig
from solar_irradiance.pipeline import run_pipeline

__all__ = ["PipelineConfig", "SearchConfig", "run_pipeline"]
__version__ = "1.0.0"
