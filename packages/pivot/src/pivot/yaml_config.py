import yaml

# Use union types to avoid type: ignore on fallback assignment
Loader: type[yaml.SafeLoader] | type[yaml.CSafeLoader]
Dumper: type[yaml.SafeDumper] | type[yaml.CSafeDumper]

try:
    Loader = yaml.CSafeLoader
    Dumper = yaml.CSafeDumper
except AttributeError:  # pragma: no cover
    # CSafeLoader unavailable (no libyaml); SafeLoader is API-compatible
    Loader = yaml.SafeLoader
    Dumper = yaml.SafeDumper


def parse_problem(error: yaml.YAMLError | UnicodeDecodeError) -> str:
    """A parse error's first line, for a message (git conflict markers read as a scanner
    error); the error's type name when it says nothing."""
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
