"""Config file bytes that more than one test module of the config commands reads."""

TIMESTAMPS = b"remotes:\n  a: 2026-01-01T00:00:00Z\nfoo: 2026-01-01T00:00:00Z\n"
URL_KEY_RESOURCES = b"resources:\n  'https://someuser@h': 1\n"
URL_KEYS_AT_TOP_AND_IN_A_LIST = (
    b"'https://someuser@h': 1\nresources:\n  a: [{'https://someuser@h': 2}]\n"
)
# A set and a mapping inside a value, each holding a key under a tag YAML does not define, which
# ruamel reads as a `TaggedScalar`, and the same under the text tag `!!str`
TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!custom 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!custom 's3://u:SEC RET@b/y': 1}]}\n"
)
STR_TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!!str 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!!str 's3://u:SEC RET@b/y': 1}]}\n"
)
TAGGED_DEFAULT_REMOTE_KEY = b"!custom default_remote: origin\n"
# One mapping that two keys hold by an alias: shared, it holds no key that leads back to it
SHARED_MAPPING = b"d: &d {a: 1}\nx: *d\ny: *d\n"
# A text of 10,000 characters under the anchor `s`, then under `foo` a key that is a list of 50
# aliases of that text, at line 3 and again at line 5: built whole, the key holds 500,000
# characters, so a message that writes it is 50 times the file's size
_LONG_TEXT = "x" * 10_000
_LIST_OF_ALIASES = "[" + ", ".join(["*s"] * 50) + "]"
LIST_KEY_OF_A_LONG_TEXT_TWICE = (
    f"s: &s {_LONG_TEXT}\nfoo:\n  ? {_LIST_OF_ALIASES}\n  : 1\n  ? {_LIST_OF_ALIASES}\n  : 2\n"
).encode()
# The same file with a key that is a mapping holding one alias of the text
MAPPING_KEY_OF_A_LONG_TEXT_TWICE = (
    f"s: &s {_LONG_TEXT}\nfoo:\n  ? {{a: *s}}\n  : 1\n  ? {{a: *s}}\n  : 2\n"
).encode()
# A part of the text, which no message of these files shows
LONG_TEXT_PART = _LONG_TEXT[:100]
