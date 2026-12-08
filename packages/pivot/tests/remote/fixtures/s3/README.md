# Real Amazon S3 answers for run-cache rows

Captured from Amazon S3 in `us-west-2` on 2026-12-07, 18:25:11Z–18:25:16Z, using
botocore 1.40.61. The capture created a scratch bucket, saved status, headers and body at
botocore's parser boundary, then deleted its objects and bucket. The final `HeadBucket`
answered 404. Each answer is a JSON file holding the captured answer, beside a `.status` file
holding its HTTP status. `race-statuses.json` is no answer: it keeps the status of each of
the 16 creates of the race below, as a bare JSON list, with no `.status` file.

The capture command was `python capture_s3_rows.py <new-output-directory>`, with AWS
web-identity credentials supplied through the standard environment. The capture script and
authentication wrapper are not included here. The script's SHA-256 was
`0405923bd8c542150833f9b003e8c06748040a118700ed01012d149056a60da2`.

The row was `fixture/ac/p/stage/<64 zeros>.json`. The first body was
`{"output_hashes":[],"run_id":"x"}`; the replacement changed `x` to `y`.

| Answer | Real request | Status |
| --- | --- | --- |
| `create-1` | `PutObject`, `If-None-Match: *`, absent row, first body | 200 |
| `create-2` | Same conditional create, present row, replacement body | 412 `PreconditionFailed` |
| `get-missing` | `GetObject` of `fixture/none.json` | 404 `NoSuchKey` |
| `get` | `GetObject` of the row, including its quoted ETag | 200 |
| `replace-1` | `PutObject`, `If-Match: <get's ETag>`, replacement body | 200 |
| `replace-2` | Same ETag, now stale, first body | 412 `PreconditionFailed` |
| `replace-deleted` | After `DeleteObject`, conditional replace with that ETag | 404 `NoSuchKey` |
| `get-denied` | `GetObject` of `denied/ac/p/stage/<64 ones>.json`, denied by bucket policy | 403 `AccessDenied` |
| `race-statuses.json` | 16 concurrent `If-None-Match: *` creates of `fixture/race.json` | 1 × 200, 15 × 412 |

Substitutions: the scratch bucket is `pivot-test-bucket`; the account is `123456789012`;
the assumed role and session are `example-role/example-session`. No credentials or original
account, role or session identities are included. Other response bytes are unchanged.

`test_s3_stub.py::test_s3_row_calls_read_the_real_answers` serves each answer, not the race
record, over local HTTP with `AWS_ENDPOINT_URL` pointing at the server. The missing read uses a
valid absent run-cache row key; the replay keeps the original `NoSuchKey` body. aiohttp
supplies HTTP framing instead of the captured `Content-Length`, `Transfer-Encoding` and
`Connection` headers. No test reads the race record.

No 409 `ConditionalRequestConflict` was observed in the real 16-create race. The existing
`test_run_cache_rows.py::test_an_s3_conditional_conflict_is_retried` uses a constructed 409
error; it is not a captured S3 answer.
