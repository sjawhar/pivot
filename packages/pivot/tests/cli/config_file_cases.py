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
