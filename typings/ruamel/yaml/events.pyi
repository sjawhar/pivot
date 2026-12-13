from ruamel.yaml.error import StreamMark

class Event:
    start_mark: StreamMark

class NodeEvent(Event): ...

class AliasEvent(NodeEvent):
    anchor: str

class CollectionStartEvent(NodeEvent): ...
