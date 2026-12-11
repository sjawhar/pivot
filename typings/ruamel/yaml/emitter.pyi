from ruamel.yaml.events import Event

class Emitter:
    event: Event | None
    def check_simple_key(self) -> bool: ...

class RoundTripEmitter(Emitter): ...
