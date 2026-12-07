class StreamMark:
    line: int
    column: int
    index: int

class YAMLError(Exception): ...
class MarkedYAMLError(YAMLError): ...
