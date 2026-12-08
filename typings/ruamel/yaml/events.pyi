from ruamel.yaml.error import StreamMark

class Event:
    start_mark: StreamMark

class AliasEvent(Event):
    anchor: str
