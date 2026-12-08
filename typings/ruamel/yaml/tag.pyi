from typing import ClassVar

class Tag:
    attrib: ClassVar[str]
    @property
    def trval(self) -> str | None: ...
