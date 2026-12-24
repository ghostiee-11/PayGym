"""PayGym: payment-routing simulator and off-policy evaluation benchmark."""

__version__ = "0.0.1"

from paygym.evaluate import Result, evaluate  # noqa: E402
from paygym.scenarios import ids as list_scenarios  # noqa: E402
from paygym.scenarios import make  # noqa: E402

__all__ = ["Result", "evaluate", "list_scenarios", "make", "__version__"]
