# SPDX-License-Identifier: BSD-3-Clause
import json


def _json(o):
    return json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
