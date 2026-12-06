from typing import Any, Protocol


class NodeContext(Protocol):
    def tool(self, name: str, **kwargs: Any) -> Any: ...
