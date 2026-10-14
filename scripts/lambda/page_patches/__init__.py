"""String patches that add the Lambda sections to the progress page; each is idempotent."""
from .p1 import patch as _p1
from .p2 import patch2 as _p2
from .p3 import patch3 as _p3
from .p4 import patch4 as _p4
from .p5 import patch5 as _p5
from .p6 import patch6 as _p6


def apply_all(html: str) -> str:
    return _p6(_p5(_p4(_p3(_p2(_p1(html))))))
