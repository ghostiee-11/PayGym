import json

import numpy as np
import pytest

from paygym.calibration.status import _minutes, ks_uniform, parse_rss, parse_statuspage

RSS = """<rss><channel>
<item><title>a</title><link>https://s/a</link><pubDate>Wed, 27 May 2026 05:20:00 +0000</pubDate>
<description>
    Type: Incident
    Duration: 1 hour and 2 minutes
    Affected Components: API, SDK
</description></item>
<item><title>b</title><link>https://s/b</link><pubDate>Thu, 28 May 2026 05:20:00 +0000</pubDate>
<description>
    Type: Incident
    Duration: 2 days
    Affected Components: Sandbox
</description></item>
<item><title>c</title><link>https://s/c</link><pubDate>Fri, 29 May 2026 05:20:00 +0000</pubDate>
<description>
    Type: Maintenance
    Duration: 3 minutes
    Affected Components: API
</description></item>
</channel></rss>"""


def test_minutes():
    assert _minutes("2 days, 10 hours and 4 minutes") == 3484
    assert _minutes("1 minute") == 1
    with pytest.raises(ValueError):
        _minutes("soon")


def test_rss_skips_maintenance_and_flags_sandbox():
    rows = parse_rss(RSS, "juspay")
    assert [(r["id"], r["duration_min"], r["production"]) for r in rows] == [
        ("https://s/a", 62, True),
        ("https://s/b", 2880, False),
    ]
    assert rows[0]["started_at"] == "2026-05-27T05:20:00+00:00"


def test_statuspage_falls_back_to_created_at_and_drops_unresolved():
    doc = {
        "incidents": [
            {
                "id": "x",
                "created_at": "2026-01-01T00:00:00Z",
                "resolved_at": "2026-01-01T01:30:00Z",
            },
            {"id": "y", "created_at": "2026-01-02T00:00:00Z", "resolved_at": None},
        ]
    }
    rows = parse_statuspage(json.dumps(doc), "worldpay")
    assert [(r["id"], r["duration_min"], r["production"]) for r in rows] == [("x", 90, True)]


def test_ks_uniform():
    _, p = ks_uniform((np.arange(200) + 0.5) / 200)
    assert p > 0.99
    d, p = ks_uniform(np.linspace(0, 0.5, 200))
    assert d == pytest.approx(0.5, abs=0.01) and p < 1e-6
