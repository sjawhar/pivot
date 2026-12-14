# Known root causes

Fingerprint gaps found by adversarial testing. Put the ID in the log's `root_cause` field.

## Open

### RC-1: pydantic `default_factory` dependencies not followed

`_compute_schema_parts` (called from `_process_model_schema`) hashes a pydantic field's `default_factory` with `hash_function_ast`, which covers only the factory's own source. Nothing walks the helpers, classes or module values the factory names. `StageParams` is a pydantic model, so its fields have this gap. Dataclass factories are walked (`_process_dataclass_defaults`).

- `default_factory=_make_agents`, where `_make_agents` builds `AgentConfig(...)`: an edit to `AgentConfig` is missed unless a field annotation names it (field classes are walked as `fc:` edges).
- `default_factory=lambda: _make_configs(prefix)`: an edit to `_make_configs` is missed.

Severity is highest when the change keeps the values the factory produces, so the lock's `params` stay the same too.

Fix: walk the factory as a stage helper, as `_process_dataclass_defaults` does.

### RC-3: type aliases used only in annotations

With `from __future__ import annotations`, an alias used only in annotations is a string. The function reads no global for it, `get_type_hints` resolves it before `_hint_parts` (which keeps the user classes, and records a library class's module by name, which no lock holds) sees it, and the function's source does not change. So adding or removing a builtin or library type in the alias is missed. Adding a user-defined type to it is caught. Matrix row: "Type alias definition change" (⚠️).

Fix: hash each parameter's full resolved hint, not only the user classes in it.

### RC-4: module-level variable annotations

Nothing reads a module's `__annotations__`, so a type named only in a module-level variable annotation (`_BASE: RunConfig = {...}`) is never walked. This rarely changes output, because such an annotation is documentation.

Fix: walk `module.__annotations__` for the modules in the source map.

## Fixed (regression targets)

### RC-2: immutable module values

`_immutable_value_text` records exact tuples and frozensets of `bool`, `int`, `float`, `str`, `bytes` and `None`, and compiled regexes (pattern and flags), by value. Lists, dicts, sets, nested collections, enum members and class instances are refused.

Regression: `test_safe_fingerprinting.py::test_immutable_capture_is_tracked_by_value`, `test_determinism.py::test_frozenset_capture_is_deterministic_across_hash_seeds`, `test_manifest_cache_cli.py::test_editing_immutable_module_value_reruns_stage`.

### RC-5: class annotations opaque

`_expand_class` walks a user class's user bases and the user classes its statement's annotations name (`_process_class_body_dependencies`: `list[MyType]`, `A | B`, dotted names). A pydantic model also gets `_process_model_schema`. Check TypedDict-to-TypedDict chains, pydantic field types and generic arguments.

Regression: `test_fingerprint.py::test_a_class_walk_tracks_its_bases_and_annotations`, `::test_a_typed_dict_walks_the_base_its_class_statement_names`.

### RC-6: one `TYPE_CHECKING` import hides every hint

When `get_type_hints` fails, `_resolve_annotations_individually` evaluates each annotation alone, so an unresolvable name skips only itself. Check modules that mix `TYPE_CHECKING` and runtime types.

Regression: `test_fingerprint.py::test_resolve_annotations_individually_mixed`.

### RC-7: library instances in closures ignored

A global or closure value of a library type (a numpy array, a `datetime`) is refused unless unsafe fingerprinting is on (`_process_captured_value`, `_check_non_scalar_capture`). Inside a partial, a default or a loader config, `_form` records it by its state or refuses it.

Regression: `test_safe_fingerprinting.py::test_non_scalar_closure_capture_raises`, `test_fingerprint.py::test_unknown_library_value_inside_a_partial_is_refused`.

### RC-8: shared manifest keys and displaced-object AST rows

Distinct reached functions, classes or modules can share a value key. A last write on one node
or a first-reached entry across nodes used to hide another object's default, constant, external
callable, partial arguments or schema. A same-named object could also reuse another object's
persistent AST row, losing a code `owner:` contribution on a warm walk.

`_binding_scope` retains considered bindings even when `_put_value` writes nothing. Each holder
observes its written values, or explicit absence if it wrote none. A `values:<key>` digest is
added only with at least two holders and at least two distinct observations in their union.
Reach-path tags need not be unique, so every emitted key also includes one exact canonical
relation digest for the projection. This preserves pairings across holders and unordered paths
without hashing addresses. Ordinary keys stay unchanged; only an emitted key whose tags tie
selects the least final node value instead of the first-reached value.

Manifests containing `values:` are neither stored in nor replayed from the manifest cache.
Rows without `values:` retain holder validation to detect a live transition into `values:`.
The graph encoding, identity associations and replay rules are described in
[Shared value keys](../../../../docs/architecture/fingerprinting.md#shared-value-keys).

Held-loader replay retains the defining owner's MRO position in `lr:INDEX:REF` reads. Without
that index, same-named bases collapse in a reference-only lookup: a present member can hide
another base's absence, so adding an equal value wrongly replays the old row. One pass-memoized
`_owned_loader_member_lookup` indexes present and absent members by `(INDEX, REF)` for O(1)
replay lookups. The present-pair `_reachable_loader_members` interface stays unchanged.

Value tokens alone also lost the holder partition on manifest replay. An equal-valued own
class attribute or `model_config` added or removed changes the raw-MRO defining class; an
alias rebound to an equal-valued, same-named module merges or splits raw namespace holders.
Equal-content functions owning defaults have the same omission when an alias becomes a
separate function with the same code, globals and defaults, or merges back, including a
repeated partial argument that `_admit` acts on only at its first path. Distinct functions can
share or split equal globals namespaces while remaining distinct themselves; distinct loader
classes can share or split equal same-definition bases without changing their MRO indices.

The replay validator compares runtime holder sharing as well as value tokens. Equal-content
functions and namespaces can split or merge without changing a scalar read's token.
Rows without `values:` therefore retain their holder relationships in a `holder-program`
read record. Missing or invalid programs miss; no process-global owner state is stored.

`_resolves_to` and `_should_skip_persistent_cache` keep unresolved objects out of persistent AST
rows. Lambdas retain their line-and-column exemption, and builtin wrapper links preserve the
existing eligibility of stage/cache inner functions. Schema 50 keys persistent AST and manifest
rows anew, rejecting rows stored under 47, 48 and 49.

Limit: one holder that writes two values under one key still gets no `values:` entry, so an
earlier write can remain hidden. This is not a new code-multiplicity fix: repeated code bodies
and swaps among three same-named functions remain outside it; code `owner:` contributions are
separate. A values-only replay/fresh difference belongs to holder replay; an ordinary-entry or
code-hash difference concerns code-node alias replay.

Regression: `test_shared_key_values.py::test_a_value_change_under_a_shared_key_reruns_the_stage`,
`::test_a_shared_key_value_in_a_loader_reruns_the_stage`,
`::test_missing_name_invalidates_manifest_cache`,
`::test_held_loader_same_named_mro_owners_invalidate_manifest_cache`,
`::test_live_loader_missing_name_changes_manifest`,
`::test_a_second_process_on_a_warm_state_gives_the_cold_manifest`,
`::test_only_an_object_its_name_holds_uses_the_persistent_row`,
`::test_a_manifest_cached_under_schema_47_is_not_replayed`,
`::test_equal_or_absent_observations_add_no_values_entry[wrapper-parameter-named-wrapped]`,
`test_shared_key_owner_replay.py::test_equal_class_attribute_owner_change_keeps_replay_equal_to_a_fresh_walk`,
`test_shared_key_partial_owner_replay.py::test_a_partial_function_holder_alias_keeps_replay_equal_to_a_fresh_walk`,
`test_shared_key_reach_owner_replay.py::test_repeated_function_paths_preserve_their_globals_holder_partition`,
`::test_an_intermediate_alias_split_with_the_same_holders_declines_and_rebuilds`,
`::test_holder_cycles_and_both_views_of_one_loader_class_replay_a_stored_row`,
`test_shared_key_binding_owner_replay.py::test_equal_module_values_keep_replay_equal_to_a_fresh_walk_when_namespace_sharing_changes`,
`::test_equal_model_config_owner_change_keeps_replay_equal_to_a_fresh_walk`,
`::test_same_definition_function_value_holders_preserve_replay`,
`::test_deleting_an_equal_held_loader_base_value_invalidates_a_row_without_values`
(the last is an existing indexed-value boundary, not independent owner-label evidence),
`::test_equal_global_namespaces_keep_replay_equal_to_a_fresh_walk_when_sharing_changes`,
`::test_equal_loader_mro_holders_keep_replay_equal_to_a_fresh_walk_when_sharing_changes`,
`::test_root_function_holder_alias_keeps_replay_equal_to_a_fresh_walk`
(each in both `split-two-holders-into-three` and `merge-three-holders-into-two` directions),
`test_shared_key_code_only_context.py::test_code_only_label_context_preserves_value_pairing`,
`test_shared_key_relations.py::test_library_module_context_preserves_value_pairing`,
`::test_library_module_bindings_preserve_value_pairing`,
`::test_callee_code_bindings_preserve_value_pairing`,
`::test_outside_anchors_preserve_secondary_pairing`,
`::test_ordered_duplicate_functions_preserve_value_pairing`,
`::test_values_manifest_is_not_cached_after_code_branch_reordering`,
and `test_shared_key_corpus.py::test_corpus_manifests_agree_cold_warm_and_replayed`.
