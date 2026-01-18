from dataclasses import dataclass
from typing import Optional


@dataclass
class TestResult:
    statistic: Optional[float]
    pvalue: Optional[float]
